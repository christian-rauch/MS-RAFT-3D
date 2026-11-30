#!/usr/bin/env python3
import sys
sys.path.append('.')

import os
import argparse

import numpy as np
import torch

from lietorch import SE3

from raft3d.raft3d import RAFT3D

from utils import normalize_image
from config.config_loader import load_config

from tartanair_dataloader import make_dataloader


RV_WEIGHT = 0.2
DZ_WEIGHT = 100.0


class MetricsAccumulator:
    """ Stores metrics dicts over multiple iterations and computes averages """

    def __init__(self):
        self.sums = {}
        self.counts = {}

    def push(self, metrics):
        for key, value in metrics.items():
            self.sums[key] = self.sums.get(key, 0.0) + value
            self.counts[key] = self.counts.get(key, 0) + 1

    def average(self):
        return {key: self.sums[key] / self.counts[key] for key in self.sums}

    def reset(self):
        self.sums = {}
        self.counts = {}


def matrix_to_quaternion(R):
    """Convert rotation matrix (..., 3, 3) to quaternion (..., 4), xyzw."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    qw = 0.5 * torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=0))
    qx = 0.5 * torch.copysign(
        torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=0)), m21 - m12
    )
    qy = 0.5 * torch.copysign(
        torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=0)), m02 - m20
    )
    qz = 0.5 * torch.copysign(
        torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=0)), m10 - m01
    )

    return torch.stack([qx, qy, qz, qw], dim=-1)


def matrix_to_se3(T):
    t = T[..., :3, 3]
    q = matrix_to_quaternion(T[..., :3, :3])
    return SE3(torch.cat([t, q], dim=-1)).log()


def loss_fn(flow2d_est, flow2d_rev, flow_gt, valid_mask, gamma=0.9):
    """ Loss function defined over sequence of flow predictions """

    N = len(flow2d_est)
    loss = 0.0

    for i in range(N):
        w = gamma**(N - i - 1)
        fl_rev = flow2d_rev[i]

        fl_est, dz_est = flow2d_est[i].split([2, 1], dim=-1)
        fl_gt, dz_gt = flow_gt.split([2, 1], dim=-1)

        loss += w * (valid_mask * (fl_est - fl_gt).abs()).mean()
        loss += w * DZ_WEIGHT * (valid_mask * (dz_est - dz_gt).abs()).mean()
        loss += w * RV_WEIGHT * (valid_mask * (fl_rev - fl_gt).abs()).mean()

    epe_2d = (fl_est - fl_gt).norm(dim=-1)
    epe_2d = epe_2d.view(-1)[valid_mask.view(-1)]

    epe_dz = (dz_est - dz_gt).norm(dim=-1)
    epe_dz = epe_dz.view(-1)[valid_mask.view(-1)]

    metrics = {
        'epe2d': epe_2d.mean().item(),
        'epedz': epe_dz.mean().item(),
        '1px': (epe_2d < 1).float().mean().item(),
        '3px': (epe_2d < 3).float().mean().item(),
        '5px': (epe_2d < 5).float().mean().item(),
    }

    return loss, metrics


def fetch_dataloader(args):
    eval_loader = make_dataloader(
        root="/mnt/cps_persistent1_shared/datasets/public/TartanAir/data_v2",
        envs=["ArchVizTinyHouseDay"],
        difficulties=["easy"],
        trajectories=["P000"],
        camera="lcam_back",
        frame_sep=args.frameskip,
        loader_workers=1,
        batch_size=1,
    )
    return eval_loader


@torch.no_grad
def eval(args, config):

    iteration = int(
        os.path.splitext(os.path.basename(args.ckpt))[0].rsplit('_', 1)[1]
    )

    print("iteration:", iteration)

    eval_loader = fetch_dataloader(args)

    print("dataset size", len(eval_loader))

    model = torch.nn.DataParallel(RAFT3D(config), device_ids=config["gpus"])
    model.load_state_dict(torch.load(args.ckpt), strict=False)
    model.cuda()
    model.eval()

    ma = MetricsAccumulator()

    os.makedirs(args.output_dir, exist_ok=True)

    dataiter = iter(eval_loader)

    for i in range(len(eval_loader)):

        data_blob = next(dataiter)

        image1, image2, depth1, depth2, flow_gt, intrinsics = [
            data_blob[x].cuda()
            for x in ["image1", "image2", "depth1", "depth2", "flowxyz", "intrinsics"]
        ]
        pose1, pose2 = [
            data_blob[x].cuda()
            for x in ["pose1", "pose2"]
        ]

        # Ground-truth camera transformation from second camera pose to previous
        T21 = torch.linalg.inv(pose2) @ pose1
        twist_se3_21 = matrix_to_se3(T21)

        image1 = normalize_image(image1.float())
        image2 = normalize_image(image2.float())

        valid_mask = (depth1 < 255.0).unsqueeze(-1)

        # Original flow evaluation
        flow2d_est, flow2d_rev = model(
            image1, image2, depth1, depth2, intrinsics,
            iters=config["iterations"], train_mode=True
        )
        loss, metrics = loss_fn(flow2d_est, flow2d_rev, flow_gt, valid_mask)

        ma.push(metrics)

        # Estimate SE(3) twist field
        Ts_up = model(
            image1, image2, depth1, depth2, intrinsics,
            iters=config["iterations"], train_mode=False
        )

        twist_se3 = Ts_up.log()

        # Export true and estimated twist fields
        twist_estimated = twist_se3.squeeze(0).cpu().numpy()

        twist_true = np.broadcast_to(
            twist_se3_21.squeeze(0).cpu().numpy(),
            twist_estimated.shape
        ).copy()

        # Compute position and orientation error magnitudes directly from transformation matrices.
        #
        # position_error:
        #   Euclidean translation error ||t_estimated - t_true||.
        #   Units: same as the translation units in the input poses (metres for TartanAir).
        #   Range: [0, +inf).
        #
        # orientation_error:
        #   Geodesic rotation error on SO(3):
        #   acos((trace(R_estimated @ R_true.T) - 1) / 2).
        #   Units: radians.
        #   Range: [0, pi].
        T_error = Ts_up.matrix() @ torch.linalg.inv(T21).unsqueeze(1).unsqueeze(1)

        position_error = torch.linalg.norm(T_error[..., :3, 3], dim=-1)

        trace = torch.diagonal(
            T_error[..., :3, :3], dim1=-2, dim2=-1
        ).sum(dim=-1)

        cos_angle = torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0)
        orientation_error = torch.acos(cos_angle)

        # Print mean position and orientation errors
        print(
            f"Sample {i:06d}: "
            f"Mean position error: {position_error.mean().item():.6f} m, "
            f"Mean orientation error: {orientation_error.mean().item():.6f} rad"
        )

        np.savez_compressed(
            os.path.join(args.output_dir, f"sample_{i:06d}.npz"),
            twist_true=twist_true,
            twist_estimated=twist_estimated,
            position_error=position_error.squeeze(0).cpu().numpy(),
            orientation_error=orientation_error.squeeze(0).cpu().numpy(),
        )

    metrics_avg = ma.average()
    print(iteration, "average", metrics_avg)

    write_metrics_csv({iteration: metrics_avg}, os.path.join(args.output_dir, "metrics.csv"))


def write_metrics_csv(all_metrics, csv_path):
    import csv

    fieldnames = set()
    for metrics in all_metrics.values():
        fieldnames.update(metrics.keys())
    fieldnames = ['iteration'] + sorted(fieldnames)

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for iteration in sorted(all_metrics.keys()):
            row = {'iteration': iteration}
            row.update(all_metrics[iteration])
            writer.writerow(row)

    print(f"wrote metrics to {csv_path}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('ckpt', help='checkpoint to restore')
    parser.add_argument('--config', help='Training configuration file (needed to construct the model)')
    parser.add_argument('--frameskip', type=int, default=1, help='Frame separation for the dataloader')
    parser.add_argument('--output_dir', default='twist_exports')

    args = parser.parse_args()

    config = load_config(args)

    # make sure the config loader does not trigger a checkpoint restore
    config["checkpoint_load_path"] = None

    print(config)
    eval(args, config)
