from __future__ import annotations

"""
Example:
python data_converter/debug/debug_ft_alignment_lerobot_v3.py \
  --dataset-path data/zml_data/wrench_bg_lerobotv3_zml_img \
  --ft-dataset-path data/zml_data/wrench_bg_lerobotv3_zml_ft_120hz \
  --ft-window-sec 0.0333333333 --ft-steps 4 --min-valid-ft 4 --num-samples 12

"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_TASK_CONFIG = (
    REPO_ROOT
    / "diffusion_policy"
    / "config"
    / "lerobot_v3"
    / "task_lerobot_v3"
    / "pick_n_place_ft"
    / "hirol_fr3_pnp_cam_state_ft_to_ee_unet.yaml"
)


def _parse_indices(raw: str | None) -> list[int] | None:
    if raw is None or raw.strip() == "":
        return None
    result = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        result.append(int(part))
    return result


def _evenly_spaced_indices(length: int, count: int) -> list[int]:
    import numpy as np

    if length <= 0:
        return []
    count = max(1, min(count, length))
    return np.linspace(0, length - 1, count).round().astype(np.int64).tolist()


def _set_ft_steps(shape_meta: dict, ft_steps: int | None) -> int:
    ft_keys = [
        key for key, attr in shape_meta["obs"].items()
        if attr.get("type") == "ft"
    ]
    if len(ft_keys) != 1:
        raise ValueError(f"Expected exactly one type='ft' obs key, got {ft_keys}.")
    ft_key = ft_keys[0]
    shape = list(shape_meta["obs"][ft_key]["shape"])
    if len(shape) != 2:
        raise ValueError(f"FT obs {ft_key!r} must have shape [K, D], got {shape}.")
    if ft_steps is not None:
        shape[0] = int(ft_steps)
        shape_meta["obs"][ft_key]["shape"] = shape
    return int(shape_meta["obs"][ft_key]["shape"][0])


def _build_dataset_kwargs(args: argparse.Namespace) -> dict:
    import yaml

    task_config = args.task_config.expanduser().resolve()
    with task_config.open("r", encoding="utf-8") as f:
        task_cfg = yaml.safe_load(f)

    dataset_cfg = dict(task_cfg["dataset"])
    dataset_cfg.pop("_target_", None)

    shape_meta = copy.deepcopy(task_cfg["shape_meta"])
    _relax_schema_for_alignment_debug(
        shape_meta=shape_meta,
        dataset_cfg=dataset_cfg,
        dataset_path=args.dataset_path.expanduser().resolve(),
    )
    ft_steps = _set_ft_steps(shape_meta, args.ft_steps)

    dataset_cfg["shape_meta"] = shape_meta
    dataset_cfg["dataset_path"] = str(args.dataset_path.expanduser().resolve())
    dataset_cfg["ft_dataset_path"] = str(args.ft_dataset_path.expanduser().resolve())
    dataset_cfg["horizon"] = args.horizon
    dataset_cfg["n_obs_steps"] = args.n_obs_steps
    dataset_cfg["n_latency_steps"] = args.n_latency_steps
    dataset_cfg["pad_before"] = args.n_obs_steps - 1 + args.n_latency_steps
    dataset_cfg["pad_after"] = args.n_action_steps - 1
    dataset_cfg["ft_steps"] = ft_steps
    dataset_cfg["ft_window_sec"] = args.ft_window_sec
    dataset_cfg["preload_images"] = False
    dataset_cfg["load_result_add"] = "ram"
    dataset_cfg["local_files_only"] = True
    dataset_cfg["val_ratio"] = args.val_ratio
    dataset_cfg["seed"] = args.seed
    dataset_cfg["max_train_episodes"] = args.max_train_episodes

    if args.timestamp_step_sec is not None:
        dataset_cfg["timestamp_step_sec"] = args.timestamp_step_sec
    if args.timestamp_tolerance_sec is not None:
        dataset_cfg["timestamp_tolerance_sec"] = args.timestamp_tolerance_sec
    if args.window_sampling_strategy is not None:
        dataset_cfg["window_sampling_strategy"] = args.window_sampling_strategy

    return dataset_cfg


def _load_feature_schema(dataset_path: Path) -> dict:
    info_path = dataset_path / "meta" / "info.json"
    with info_path.open("r", encoding="utf-8") as f:
        info = json.load(f)
    return dict(info.get("features", {}))


def _first_existing(features: dict, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in features:
            return name
    return None


def _feature_spec_name(spec) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict) and isinstance(spec.get("field"), str):
        return spec["field"]
    raise ValueError(f"Invalid feature spec: {spec!r}")


def _relax_schema_for_alignment_debug(
    shape_meta: dict,
    dataset_cfg: dict,
    dataset_path: Path,
) -> None:
    features = _load_feature_schema(dataset_path)

    lowdim_groups = dict(dataset_cfg.get("lowdim_feature_groups") or {})
    for obs_key, attr in list(shape_meta.get("obs", {}).items()):
        if attr.get("type") != "low_dim":
            continue
        configured = list(lowdim_groups.get(obs_key, []))
        if configured and all(
            _feature_spec_name(spec) in features
            for spec in configured
        ):
            continue
        fallback = _first_existing(
            features,
            [
                "observation.state",
                "observation.joint",
                "observation.ee_state.ee_pose",
                "observation.velocity",
                "observation.torque",
            ],
        )
        if fallback is None:
            continue
        lowdim_groups[obs_key] = [fallback]
        shape_meta["obs"][obs_key]["shape"] = list(features[fallback]["shape"])
    dataset_cfg["lowdim_feature_groups"] = lowdim_groups

    configured_action = list(dataset_cfg.get("action_feature_fields") or [])
    if configured_action and all(
        _feature_spec_name(spec) in features
        for spec in configured_action
    ):
        return
    fallback_action = _first_existing(
        features,
        [
            "action",
            "action.gripper_state",
            "action.ee_pose",
        ],
    )
    if fallback_action is not None:
        dataset_cfg["action_feature_fields"] = [fallback_action]
        shape_meta["action"]["shape"] = list(features[fallback_action]["shape"])


def _format_float(value: float | None, precision: int = 6) -> str:
    import numpy as np

    if value is None or not np.isfinite(value):
        return "nan"
    return f"{float(value):.{precision}f}"


def _valid_ft_summary(dataset: HirolLeRobotV3Dataset, obs_idx: int):
    import numpy as np

    ft_window, ft_mask = dataset._sample_ft_window(obs_idx)
    episode_idx = int(dataset.episode_index[obs_idx])
    t_img = float(dataset.timestamps[obs_idx])
    target_start = t_img - dataset.ft_window_sec
    target_timestamps = np.linspace(
        target_start,
        t_img,
        dataset.ft_steps,
        endpoint=False,
        dtype=np.float64,
    )
    timestamp_epsilon = max(
        1e-9,
        4.0
        * np.finfo(np.float32).eps
        * max(1.0, abs(target_start), abs(t_img)),
    )

    ft_episode_range = dataset.ft_episode_ranges[episode_idx]
    ft_ts = dataset.ft_timestamps[ft_episode_range.start:ft_episode_range.stop]
    left_idx = int(
        np.searchsorted(
            ft_ts,
            target_start - timestamp_epsilon,
            side="left",
        )
    )
    right_idx = int(
        np.searchsorted(
            ft_ts,
            t_img - timestamp_epsilon,
            side="left",
        )
    )
    raw_count = max(0, right_idx - left_idx)
    raw_ts = ft_ts[left_idx:right_idx]

    valid = ft_mask.astype(bool)
    valid_count = int(valid.sum())
    if valid_count > 0:
        valid_target_ts = target_timestamps[valid]
        aligned_min = float(valid_target_ts.min())
        aligned_max = float(valid_target_ts.max())
    else:
        aligned_min = None
        aligned_max = None

    raw_min = float(raw_ts.min()) if raw_ts.size else None
    raw_max = float(raw_ts.max()) if raw_ts.size else None
    raw_in_half_open_window = bool(
        raw_ts.size == 0
        or (
            np.all(raw_ts >= target_start - timestamp_epsilon)
            and np.all(raw_ts < t_img - timestamp_epsilon)
        )
    )
    target_grid_is_half_open = bool(
        target_timestamps.shape == (dataset.ft_steps,)
        and np.all(target_timestamps >= target_start)
        and np.all(target_timestamps < t_img)
    )
    target_step_sec = (
        float(target_timestamps[1] - target_timestamps[0])
        if dataset.ft_steps > 1
        else float(dataset.ft_window_sec)
    )
    expected_target_step_sec = float(dataset.ft_window_sec / dataset.ft_steps)
    target_step_matches = bool(
        np.isclose(
            target_step_sec,
            expected_target_step_sec,
            rtol=1e-9,
            atol=1e-12,
        )
    )
    invalid_slots_are_zero = bool(
        np.all(ft_window[~valid] == 0)
    )
    expected_boundary_padding = bool(
        ft_ts.size > 0
        and t_img <= ft_ts[0] + timestamp_epsilon
        and target_start < ft_ts[0] - timestamp_epsilon
    )

    return {
        "ft_window": ft_window,
        "ft_mask": ft_mask,
        "episode_idx": episode_idx,
        "t_img": t_img,
        "target_start": target_start,
        "raw_count": raw_count,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "aligned_min": aligned_min,
        "aligned_max": aligned_max,
        "valid_count": valid_count,
        "raw_in_half_open_window": raw_in_half_open_window,
        "target_grid_is_half_open": target_grid_is_half_open,
        "target_step_sec": target_step_sec,
        "expected_target_step_sec": expected_target_step_sec,
        "target_step_matches": target_step_matches,
        "invalid_slots_are_zero": invalid_slots_are_zero,
        "expected_boundary_padding": expected_boundary_padding,
    }


def debug_alignment(
    dataset: HirolLeRobotV3Dataset,
    sample_indices: Iterable[int],
    min_valid_ft: int,
) -> int:
    import numpy as np

    failures = 0
    print("dataset_len:", len(dataset))
    print("main_frames:", dataset.dataset_length)
    print("main_episodes:", len(dataset.episode_ranges))
    print("ft_frames:", 0 if dataset.ft_data is None else len(dataset.ft_data))
    print("ft_episodes:", 0 if dataset.ft_episode_ranges is None else len(dataset.ft_episode_ranges))
    print("ft_window_sec:", dataset.ft_window_sec)
    print("ft_steps:", dataset.ft_steps)
    print("ft_dim:", dataset.ft_dim)
    print("")

    for sample_idx in sample_indices:
        if sample_idx < 0 or sample_idx >= len(dataset):
            print(f"sample_idx={sample_idx} FAIL index_out_of_range")
            failures += 1
            continue
        sequence_indices = dataset._sample_indices_to_sequence(int(sample_idx))
        if dataset.window_sampling_strategy == "timestamp":
            sequence_indices = dataset._retime_sequence_indices(sequence_indices)
        obs_indices = sequence_indices[: dataset.n_obs_steps]
        sequence_ft, sequence_mask = dataset._sample_ft_sequence(obs_indices)

        print(f"sample_idx={sample_idx} obs_indices={obs_indices.tolist()}")
        for obs_pos, obs_idx in enumerate(obs_indices):
            summary = _valid_ft_summary(dataset, int(obs_idx))
            sequence_matches = bool(
                np.array_equal(sequence_ft[obs_pos], summary["ft_window"])
                and np.array_equal(sequence_mask[obs_pos], summary["ft_mask"])
            )
            structure_ok = (
                summary["raw_in_half_open_window"]
                and summary["target_grid_is_half_open"]
                and summary["target_step_matches"]
                and summary["invalid_slots_are_zero"]
                and sequence_matches
                and summary["ft_window"].shape == (dataset.ft_steps, dataset.ft_dim)
                and summary["ft_mask"].shape == (dataset.ft_steps,)
            )
            enough_ft = summary["valid_count"] >= min_valid_ft
            ok = structure_ok and (
                enough_ft or summary["expected_boundary_padding"]
            )
            if not ok:
                failures += 1
            if ok and summary["expected_boundary_padding"] and not enough_ft:
                status = "PAD"
            else:
                status = "OK" if ok else "FAIL"
            print(
                "  "
                f"obs_pos={obs_pos} obs_idx={int(obs_idx)} ep={summary['episode_idx']} "
                f"t_img={_format_float(summary['t_img'])} "
                f"query=[{_format_float(summary['target_start'])}, {_format_float(summary['t_img'])}) "
                f"raw_count={summary['raw_count']} "
                f"raw_range=[{_format_float(summary['raw_min'])}, {_format_float(summary['raw_max'])}] "
                f"aligned_range=[{_format_float(summary['aligned_min'])}, {_format_float(summary['aligned_max'])}] "
                f"target_dt={_format_float(summary['target_step_sec'], precision=9)} "
                f"mask={summary['valid_count']}/{dataset.ft_steps} "
                f"min_valid_ft={min_valid_ft} "
                f"raw_half_open={summary['raw_in_half_open_window']} "
                f"grid_half_open={summary['target_grid_is_half_open']} "
                f"target_dt_ok={summary['target_step_matches']} "
                f"invalid_zero={summary['invalid_slots_are_zero']} "
                f"sequence_match={sequence_matches} "
                f"boundary_padding={summary['expected_boundary_padding']} "
                f"{status}"
            )
        print("")

    print("alignment_check:", "ok" if failures == 0 else f"failed ({failures})")
    return failures


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Debug FT-to-image timestamp alignment for HirolLeRobotV3Dataset."
    )
    parser.add_argument("--dataset-path", type=Path, required=True, help="Main LeRobot v3 dataset path.")
    parser.add_argument("--ft-dataset-path", type=Path, required=True, help="FT LeRobot v3 dataset path.")
    parser.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG, help="FT task yaml.")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--n-obs-steps", type=int, default=2)
    parser.add_argument("--n-action-steps", type=int, default=8)
    parser.add_argument("--n-latency-steps", type=int, default=0)
    parser.add_argument("--ft-window-sec", type=float, default=0.05)
    parser.add_argument("--ft-steps", type=int, default=None, help="Override shape_meta FT K.")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-episodes", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=8, help="Number of evenly spaced training samples to inspect.")
    parser.add_argument("--sample-indices", type=str, default=None, help="Comma-separated dataset sample indices.")
    parser.add_argument(
        "--min-valid-ft",
        type=int,
        default=1,
        help="Minimum valid aligned FT points per obs window before the check fails.",
    )
    parser.add_argument("--timestamp-step-sec", type=float, default=None)
    parser.add_argument("--timestamp-tolerance-sec", type=float, default=None)
    parser.add_argument(
        "--window-sampling-strategy",
        choices=("idx", "timestamp"),
        default=None,
        help="Override task dataset window_sampling_strategy.",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    from diffusion_policy.dataset.hirol_lerobot_v3_dataset import HirolLeRobotV3Dataset

    dataset_kwargs = _build_dataset_kwargs(args)
    dataset = HirolLeRobotV3Dataset(**dataset_kwargs)
    sample_indices = _parse_indices(args.sample_indices)
    if sample_indices is None:
        sample_indices = _evenly_spaced_indices(len(dataset), args.num_samples)
    failures = debug_alignment(dataset, sample_indices, min_valid_ft=args.min_valid_ft)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
