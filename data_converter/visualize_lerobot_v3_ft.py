from __future__ import annotations

"""
Visualize force/torque signals stored in a LeRobot v3 dataset.

Example:
python data_converter/visualize_lerobot_v3_ft.py \
  --dataset-path data/zml_data/wrench_bg_lerobotv3_zml_ft \
  --episodes 0,1,2
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


DEFAULT_DATASET_PATH = Path("data/zml_data/wrench_bg_lerobotv3_zml_ft")
FT_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")


def _parse_episode_selection(raw: str, available: np.ndarray) -> list[int]:
    available_set = {int(value) for value in available}
    if raw.strip().lower() == "all":
        return sorted(available_set)

    selected: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", maxsplit=1)
            start = int(start_raw)
            end = int(end_raw)
            if end < start:
                raise ValueError(f"Invalid episode range {part!r}.")
            selected.update(range(start, end + 1))
        else:
            selected.add(int(part))

    missing = sorted(selected - available_set)
    if missing:
        raise ValueError(
            f"Episodes not found: {missing}. Available episodes: {sorted(available_set)}"
        )
    return sorted(selected)


def _load_info(dataset_path: Path) -> dict:
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot v3 info file not found: {info_path}")
    with info_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _load_columns(dataset_path: Path, feature_key: str) -> tuple[np.ndarray, ...]:
    parquet_files = sorted((dataset_path / "data").glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No parquet files found under: {dataset_path / 'data'}"
        )

    feature_parts: list[np.ndarray] = []
    timestamp_parts: list[np.ndarray] = []
    frame_parts: list[np.ndarray] = []
    episode_parts: list[np.ndarray] = []

    for parquet_path in parquet_files:
        table = pq.read_table(
            parquet_path,
            columns=[feature_key, "timestamp", "frame_index", "episode_index"],
        )
        feature = np.asarray(table[feature_key].to_pylist(), dtype=np.float64)
        if feature.ndim != 2:
            raise ValueError(
                f"Expected {feature_key!r} to have shape [N, D], got {feature.shape} "
                f"in {parquet_path}."
            )
        feature_parts.append(feature)
        timestamp_parts.append(
            np.asarray(table["timestamp"].to_numpy(), dtype=np.float64).reshape(-1)
        )
        frame_parts.append(
            np.asarray(table["frame_index"].to_numpy(), dtype=np.int64).reshape(-1)
        )
        episode_parts.append(
            np.asarray(table["episode_index"].to_numpy(), dtype=np.int64).reshape(-1)
        )

    return (
        np.concatenate(feature_parts, axis=0),
        np.concatenate(timestamp_parts, axis=0),
        np.concatenate(frame_parts, axis=0),
        np.concatenate(episode_parts, axis=0),
    )


def _estimate_frequency(timestamps: np.ndarray) -> tuple[float | None, float | None]:
    diffs = np.diff(timestamps)
    positive_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if positive_diffs.size == 0:
        return None, None
    median_dt = float(np.median(positive_diffs))
    return median_dt, 1.0 / median_dt


def _downsample_indices(length: int, max_points: int | None) -> np.ndarray:
    if max_points is None or max_points <= 0 or length <= max_points:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, max_points).round().astype(np.int64)


def _plot_episode(
    *,
    episode_index: int,
    ft: np.ndarray,
    timestamps: np.ndarray,
    frame_indices: np.ndarray,
    x_axis: str,
    output_path: Path,
    dpi: int,
    max_points: int | None,
    show: bool,
) -> None:
    if ft.shape[1] != 6:
        raise ValueError(
            f"FT visualization expects six channels, got shape {ft.shape}."
        )

    sample_indices = _downsample_indices(len(ft), max_points)
    plot_ft = ft[sample_indices]
    if x_axis == "timestamp":
        x = timestamps[sample_indices]
        x_label = "Timestamp (s)"
    else:
        x = frame_indices[sample_indices]
        x_label = "Frame index"

    median_dt, measured_hz = _estimate_frequency(timestamps)
    frequency_text = "unknown frequency"
    if measured_hz is not None:
        frequency_text = f"median dt={median_dt:.6f}s, measured={measured_hz:.2f}Hz"

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True,
        constrained_layout=True,
    )

    for channel, label in enumerate(FT_LABELS[:3]):
        axes[0].plot(x, plot_ft[:, channel], linewidth=0.9, label=label)
    axes[0].set_ylabel("Force")
    axes[0].set_title("Force channels")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", ncol=3)

    for channel, label in enumerate(FT_LABELS[3:], start=3):
        axes[1].plot(x, plot_ft[:, channel], linewidth=0.9, label=label)
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel("Torque")
    axes[1].set_title("Torque channels")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", ncol=3)

    fig.suptitle(
        f"LeRobot v3 FT episode {episode_index} | "
        f"frames={len(ft)} | {frequency_text}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


def _print_episode_summary(
    episode_index: int,
    ft: np.ndarray,
    timestamps: np.ndarray,
    output_path: Path,
) -> None:
    median_dt, measured_hz = _estimate_frequency(timestamps)
    duration = (
        float(timestamps[-1] - timestamps[0])
        if len(timestamps) > 1
        else 0.0
    )
    print(
        f"episode={episode_index} frames={len(ft)} "
        f"time=[{timestamps[0]:.6f}, {timestamps[-1]:.6f}] "
        f"duration={duration:.6f}s "
        f"median_dt={median_dt if median_dt is not None else float('nan'):.9f}s "
        f"measured_hz={measured_hz if measured_hz is not None else float('nan'):.3f} "
        f"output={output_path}"
    )
    for channel, label in enumerate(FT_LABELS):
        values = ft[:, channel]
        print(
            f"  {label}: min={np.min(values):.6f} max={np.max(values):.6f} "
            f"mean={np.mean(values):.6f} std={np.std(values):.6f}"
        )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize six-axis FT data in a LeRobot v3 dataset."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="LeRobot v3 dataset root.",
    )
    parser.add_argument(
        "--feature-key",
        default="observation.ft",
        help="Six-dimensional FT feature key.",
    )
    parser.add_argument(
        "--episodes",
        default="all",
        help="Episode selection: 'all', comma-separated values, or ranges such as 0-4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <dataset-path>/visualizations/ft.",
    )
    parser.add_argument(
        "--x-axis",
        choices=("timestamp", "frame"),
        default="timestamp",
    )
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional plotting-only downsampling limit per episode.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively in addition to saving them.",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    dataset_path = args.dataset_path.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else dataset_path / "visualizations" / "ft"
    )

    info = _load_info(dataset_path)
    features = info.get("features", {})
    if args.feature_key not in features:
        raise KeyError(
            f"Feature {args.feature_key!r} not found. Available features: "
            f"{sorted(features)}"
        )

    ft, timestamps, frame_indices, episode_indices = _load_columns(
        dataset_path,
        args.feature_key,
    )
    if not (
        len(ft) == len(timestamps) == len(frame_indices) == len(episode_indices)
    ):
        raise ValueError("Loaded LeRobot columns have inconsistent lengths.")

    available_episodes = np.unique(episode_indices)
    selected_episodes = _parse_episode_selection(
        args.episodes,
        available_episodes,
    )

    print("dataset:", dataset_path)
    print("metadata_fps:", info.get("fps"))
    print("total_frames:", len(ft))
    print("available_episodes:", available_episodes.tolist())
    print("selected_episodes:", selected_episodes)

    for episode_index in selected_episodes:
        mask = episode_indices == episode_index
        episode_ft = ft[mask]
        episode_timestamps = timestamps[mask]
        episode_frames = frame_indices[mask]
        output_path = output_dir / f"episode_{episode_index:06d}_ft.png"

        _plot_episode(
            episode_index=episode_index,
            ft=episode_ft,
            timestamps=episode_timestamps,
            frame_indices=episode_frames,
            x_axis=args.x_axis,
            output_path=output_path,
            dpi=args.dpi,
            max_points=args.max_points,
            show=args.show,
        )
        _print_episode_summary(
            episode_index,
            episode_ft,
            episode_timestamps,
            output_path,
        )


if __name__ == "__main__":
    main()
