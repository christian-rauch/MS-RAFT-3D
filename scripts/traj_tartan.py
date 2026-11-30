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


def fetch_dataloader(args):
    return make_dataloader(
        root="/mnt/cps_persistent1_shared/datasets/public/TartanAir/data_v2",
        envs=["ArchVizTinyHouseDay"],
        difficulties=["easy"],
        trajectories=["P000"],
        camera="lcam_back",
        frame_sep=args.frameskip,
        seq_stride=args.frameskip,
        loader_workers=1,
        batch_size=1,
    )


def estimate_global_transform(Ts_up):
    twists = Ts_up.log()
    twists = twists.reshape(twists.shape[0], -1, 6)

    twist = torch.nanmedian(twists, dim=1).values

    if not torch.isfinite(twist).all():
        raise RuntimeError("Non-finite transformation estimate.")

    return SE3.exp(twist).matrix()


@torch.no_grad()
def eval(args, config):

    iteration = int(
        os.path.splitext(os.path.basename(args.ckpt))[0].rsplit('_', 1)[1]
    )

    print("Iteration:", iteration)

    eval_loader = fetch_dataloader(args)

    # __len__ returns N_images - frameskip.
    # With seq_stride=frameskip, the maximum number of
    # connected pairs is floor((N_images - 1) / frameskip).
    num_available_pairs = len(eval_loader)
    max_pairs = (
        num_available_pairs + args.frameskip - 1
    ) // args.frameskip

    print("Dataset size:", num_available_pairs)
    print("Frameskip:", args.frameskip)
    print("Maximum pairs:", max_pairs)
    print("Maximum trajectory points:", max_pairs + 1)

    model = torch.nn.DataParallel(
        RAFT3D(config),
        device_ids=config["gpus"],
    )

    model.load_state_dict(
        torch.load(args.ckpt, map_location="cpu"),
        strict=False,
    )

    model.cuda()
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    points_true = []
    points_estimated = []

    T_estimated = None
    final_pose2 = None
    num_processed = 0

    dataiter = iter(eval_loader)

    for i in range(max_pairs):

        try:
            data_blob = next(dataiter)
        except StopIteration:
            break

        image1, image2, depth1, depth2, flow_gt, intrinsics = [
            data_blob[x].cuda()
            for x in [
                "image1",
                "image2",
                "depth1",
                "depth2",
                "flowxyz",
                "intrinsics",
            ]
        ]

        pose1, pose2 = [
            data_blob[x].cuda()
            for x in ["pose1", "pose2"]
        ]

        # Ground-truth trajectory.
        T_true1 = pose1[0].detach().cpu().numpy()
        points_true.append(T_true1[:3, 3].copy())

        final_pose2 = pose2[0].detach().cpu().numpy()

        # Initialize estimated trajectory at ground-truth start.
        if T_estimated is None:
            T_estimated = pose1[0].clone()

            points_estimated.append(
                T_estimated[:3, 3].cpu().numpy().copy()
            )

        image1 = normalize_image(image1.float())
        image2 = normalize_image(image2.float())

        # Original flow forward pass, retained from the data-processing
        # pipeline. Its outputs are not used for metric computation.
        model(
            image1,
            image2,
            depth1,
            depth2,
            intrinsics,
            iters=config["iterations"],
            train_mode=True,
        )

        # Estimate SE(3) transformation field.
        Ts_up = model(
            image1,
            image2,
            depth1,
            depth2,
            intrinsics,
            iters=config["iterations"],
            train_mode=False,
        )

        # Estimate one global camera transform from the dense field.
        T_cam2_cam1 = estimate_global_transform(Ts_up)[0]

        # Update estimated camera-to-world pose.
        T_estimated = (
            T_estimated
            @ torch.linalg.inv(T_cam2_cam1)
        )

        points_estimated.append(
            T_estimated[:3, 3].cpu().numpy().copy()
        )

        num_processed += 1

        print(
            f"Processed pair {num_processed:06d}/{max_pairs:06d} "
            f"({num_processed + 1} trajectory points)"
        )

    if num_processed == 0:
        raise RuntimeError("No samples were processed.")

    # Append the final ground-truth pose.
    points_true.append(final_pose2[:3, 3].copy())

    points_true = np.asarray(points_true)
    points_estimated = np.asarray(points_estimated)

    assert points_true.shape == points_estimated.shape, (
        f"Trajectory shape mismatch: "
        f"{points_true.shape} vs {points_estimated.shape}"
    )

    np.savez_compressed(
        os.path.join(args.output_dir, "trajectory.npz"),
        points_true=points_true,
        points_estimated=points_estimated,
        frameskip=args.frameskip,
    )

    np.savetxt(
        os.path.join(args.output_dir, "groundtruth.csv"),
        points_true,
        fmt="%.9f",
        header="x y z",
        comments="",
    )

    np.savetxt(
        os.path.join(args.output_dir, "estimated.csv"),
        points_estimated,
        fmt="%.9f",
        header="x y z",
        comments="",
    )

    print()
    print("Trajectory export completed.")
    print("Processed pairs:", num_processed)
    print("Trajectory points:", len(points_true))
    print("Ground-truth shape:", points_true.shape)
    print("Estimated shape:", points_estimated.shape)
    print("Output directory:", args.output_dir)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        'ckpt',
        help='Checkpoint to restore',
    )

    parser.add_argument(
        '--config',
        help='Training configuration file (needed to construct the model)',
    )

    parser.add_argument(
        '--frameskip',
        type=int,
        default=1,
        help='Frame separation for the dataloader',
    )

    parser.add_argument(
        '--output_dir',
        default='trajectory_exports',
    )

    args = parser.parse_args()

    config = load_config(args)

    # Make sure the config loader does not trigger a checkpoint restore.
    config["checkpoint_load_path"] = None

    print(config)

    eval(args, config)
