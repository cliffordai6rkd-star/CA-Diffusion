import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.scripts.offline_infer_hirol_checkpoint import (
    _component_slices,
    _load_policy,
    _make_dataloader,
)


def _rgb_keys(cfg):
    obs_meta = cfg.shape_meta.obs
    return [key for key, attr in obs_meta.items() if attr.get("type") == "rgb"]


def _to_image(image_chw):
    image = np.asarray(image_chw)
    if image.ndim != 3:
        raise ValueError(f"Expected CHW image, got shape {image.shape}.")
    image = np.transpose(image, (1, 2, 0))
    return np.clip(image, 0.0, 1.0)


def _plot_component(ax, steps, real, pred, labels, title):
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for idx, label in enumerate(labels):
        color = colors[idx % len(colors)]
        ax.plot(steps, real[:, idx], color=color, linewidth=2.0, label=f"real {label}")
        ax.plot(
            steps,
            pred[:, idx],
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"pred {label}",
        )
    ax.set_title(title)
    ax.set_xlabel("action step")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)


def _plot_sample(
    cfg,
    obs,
    real_action,
    pred_action,
    output_path,
    sample_id,
    source_index,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    components = _component_slices(cfg)
    rgb_keys = _rgb_keys(cfg)
    steps = np.arange(real_action.shape[0])

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.05, 1.05])

    for col, key in enumerate(rgb_keys[:3]):
        ax = fig.add_subplot(grid[0, col])
        ax.imshow(_to_image(obs[key][-1]))
        ax.set_title(f"{key} | last obs frame")
        ax.axis("off")

    position_slice = components.get("ee_position", slice(0, min(3, real_action.shape[-1])))
    quaternion_slice = components.get("ee_quaternion", slice(3, min(7, real_action.shape[-1])))
    gripper_slice = components.get("gripper_state", slice(7, min(8, real_action.shape[-1])))

    ax_pos = fig.add_subplot(grid[1, 0])
    _plot_component(
        ax_pos,
        steps,
        real_action[:, position_slice],
        pred_action[:, position_slice],
        ["x", "y", "z"][: real_action[:, position_slice].shape[-1]],
        "ee_position",
    )

    ax_quat = fig.add_subplot(grid[1, 1])
    _plot_component(
        ax_quat,
        steps,
        real_action[:, quaternion_slice],
        pred_action[:, quaternion_slice],
        ["qx", "qy", "qz", "qw"][: real_action[:, quaternion_slice].shape[-1]],
        "ee_quaternion",
    )

    ax_grip = fig.add_subplot(grid[1, 2])
    _plot_component(
        ax_grip,
        steps,
        real_action[:, gripper_slice],
        pred_action[:, gripper_slice],
        ["gripper"][: real_action[:, gripper_slice].shape[-1]],
        "gripper_state",
    )

    real_pos = real_action[:, position_slice]
    pred_pos = pred_action[:, position_slice]
    real_pos_range = None
    ax_3d = fig.add_subplot(grid[2, 0], projection="3d")
    if real_pos.shape[-1] >= 3:
        real_pos_range = float(np.linalg.norm(real_pos.max(axis=0) - real_pos.min(axis=0)))
        ax_3d.plot(real_pos[:, 0], real_pos[:, 1], real_pos[:, 2], "o-", label="real")
        ax_3d.plot(pred_pos[:, 0], pred_pos[:, 1], pred_pos[:, 2], "o--", label="pred")
        for step_idx, point in enumerate(real_pos):
            ax_3d.text(point[0], point[1], point[2], str(step_idx), fontsize=7)
        ax_3d.set_xlabel("x")
        ax_3d.set_ylabel("y")
        ax_3d.set_zlabel("z")
        ax_3d.set_title("ee_position 3D trajectory")
        ax_3d.legend()
    else:
        ax_3d.text(0.5, 0.5, 0.5, "No 3D position action", ha="center")

    ax_err = fig.add_subplot(grid[2, 1:])
    abs_error = np.abs(pred_action - real_action)
    ax_err.plot(steps, abs_error[:, position_slice].mean(axis=-1), label="position mean abs error")
    ax_err.plot(
        steps,
        abs_error[:, quaternion_slice].mean(axis=-1),
        label="quaternion mean abs error",
    )
    ax_err.plot(
        steps,
        abs_error[:, gripper_slice].mean(axis=-1),
        label="gripper mean abs error",
    )
    ax_err.set_title("per-step absolute error")
    ax_err.set_xlabel("action step")
    ax_err.grid(True, alpha=0.25)
    ax_err.legend()

    mse = float(np.mean((pred_action - real_action) ** 2))
    range_text = ""
    if real_pos_range is not None:
        range_text = f" | real_pos_range={real_pos_range:.6g}"
    fig.suptitle(
        f"sample {sample_id:04d} source {source_index:04d} | "
        f"real_action vs pred_action | mse={mse:.6g}{range_text}"
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _sample_metrics(cfg, real_action, pred_action, sample_id, source_index):
    components = _component_slices(cfg)
    position_slice = components.get("ee_position", slice(0, min(3, real_action.shape[-1])))
    quaternion_slice = components.get("ee_quaternion", slice(3, min(7, real_action.shape[-1])))
    gripper_slice = components.get("gripper_state", slice(7, min(8, real_action.shape[-1])))

    real_pos = real_action[:, position_slice]
    pred_pos = pred_action[:, position_slice]
    pos_error = np.linalg.norm(pred_pos - real_pos, axis=-1)

    metrics = {
        "sample_id": sample_id,
        "source_index": source_index,
        "mse": float(np.mean((pred_action - real_action) ** 2)),
        "position_mean_error": float(np.mean(pos_error)),
        "position_max_error": float(np.max(pos_error)),
        "position_endpoint_error": float(np.linalg.norm(pred_pos[-1] - real_pos[-1])),
        "position_real_range": float(
            np.linalg.norm(real_pos.max(axis=0) - real_pos.min(axis=0))
        ),
        "position_pred_range": float(
            np.linalg.norm(pred_pos.max(axis=0) - pred_pos.min(axis=0))
        ),
    }

    real_quat = real_action[:, quaternion_slice]
    pred_quat = pred_action[:, quaternion_slice]
    if real_quat.size > 0:
        metrics["quaternion_mean_abs_error"] = float(np.mean(np.abs(pred_quat - real_quat)))
        metrics["quaternion_max_abs_error"] = float(np.max(np.abs(pred_quat - real_quat)))

    real_gripper = real_action[:, gripper_slice]
    pred_gripper = pred_action[:, gripper_slice]
    if real_gripper.size > 0:
        metrics["gripper_mean_abs_error"] = float(np.mean(np.abs(pred_gripper - real_gripper)))
        metrics["gripper_max_abs_error"] = float(np.max(np.abs(pred_gripper - real_gripper)))
    return metrics


def _write_summary(args, saved, seen, skipped_static, summaries):
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "seed": args.seed,
        "min_real_position_range": args.min_real_position_range,
        "saved": saved,
        "seen": seen,
        "skipped_static": skipped_static,
        "samples": summaries,
    }
    summary_path = args.output_dir / "visualization_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary_path


def main():
    parser = argparse.ArgumentParser(
        description="Visualize real_action and pred_action from a Hirol checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=["val", "train"], default="val")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument(
        "--min-real-position-range",
        type=float,
        default=0.0,
        help="Skip samples whose real ee_position 3D range is below this threshold.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    cfg, policy = _load_policy(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        device=device,
        use_ema=not args.no_ema,
    )
    dataloader = _make_dataloader(
        cfg=cfg,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_train_episodes=args.max_train_episodes,
        device=device,
    )

    saved = 0
    seen = 0
    skipped_static = 0
    summaries = []
    components = _component_slices(cfg)
    position_slice = components.get("ee_position", slice(0, 3))
    with torch.no_grad():
        for batch in dataloader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            result = policy.predict_action(batch["obs"])
            pred_action = result["action"].detach().cpu().numpy()

            start = policy.n_obs_steps - 1
            end = start + policy.n_action_steps
            real_action = batch["action"][:, start:end, :].detach().cpu().numpy()
            obs = dict_apply(batch["obs"], lambda x: x.detach().cpu().numpy())

            for batch_idx in range(pred_action.shape[0]):
                source_index = seen
                seen += 1
                real_pos = real_action[batch_idx, :, position_slice]
                if real_pos.shape[-1] >= 3:
                    real_pos_range = float(
                        np.linalg.norm(real_pos.max(axis=0) - real_pos.min(axis=0))
                    )
                    if real_pos_range < args.min_real_position_range:
                        skipped_static += 1
                        continue
                if saved >= args.max_samples:
                    summary_path = _write_summary(
                        args=args,
                        saved=saved,
                        seen=seen,
                        skipped_static=skipped_static,
                        summaries=summaries,
                    )
                    print(
                        f"saved {saved} visualization images to {args.output_dir}; "
                        f"skipped_static={skipped_static}; summary={summary_path}"
                    )
                    return
                output_path = args.output_dir / f"sample_{saved:04d}.png"
                sample_obs = {key: value[batch_idx] for key, value in obs.items()}
                summaries.append(
                    _sample_metrics(
                        cfg=cfg,
                        real_action=real_action[batch_idx],
                        pred_action=pred_action[batch_idx],
                        sample_id=saved,
                        source_index=source_index,
                    )
                )
                _plot_sample(
                    cfg=cfg,
                    obs=sample_obs,
                    real_action=real_action[batch_idx],
                    pred_action=pred_action[batch_idx],
                    output_path=output_path,
                    sample_id=saved,
                    source_index=source_index,
                )
                saved += 1

    summary_path = _write_summary(
        args=args,
        saved=saved,
        seen=seen,
        skipped_static=skipped_static,
        summaries=summaries,
    )
    print(
        f"saved {saved} visualization images to {args.output_dir}; "
        f"skipped_static={skipped_static}; summary={summary_path}"
    )


if __name__ == "__main__":
    main()
