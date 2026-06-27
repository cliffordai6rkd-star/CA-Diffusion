from __future__ import annotations

"""
Rebuild synthetic timestamps for a fixed-rate LeRobot v3 dataset.

This is intended for datasets whose samples are correct but whose timestamps
were generated with the wrong FPS. The source dataset is never modified.

Example:
python data_converter/fix_lerobot_v3_timestamps.py \
  --input-dataset data/zml_data/wrench_bg_lerobotv3_zml_ft \
  --output-dataset data/zml_data/wrench_bg_lerobotv3_zml_ft_120hz \
  --target-fps 120 \
  --reference-dataset data/zml_data/wrench_bg_lerobotv3_zml_img
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_INPUT = Path("data/zml_data/wrench_bg_lerobotv3_zml_ft")
DEFAULT_OUTPUT = Path("data/zml_data/wrench_bg_lerobotv3_zml_ft_120hz")
QUANTILES = {
    "q01": 0.01,
    "q10": 0.10,
    "q50": 0.50,
    "q90": 0.90,
    "q99": 0.99,
}


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=4)
        file.write("\n")


def _timestamp_stats(values: np.ndarray) -> dict[str, list[float | int]]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot compute timestamp statistics for an empty array.")
    stats: dict[str, list[float | int]] = {
        "min": [float(np.min(values))],
        "max": [float(np.max(values))],
        "mean": [float(np.mean(values))],
        "std": [float(np.std(values))],
        "count": [int(values.size)],
    }
    for name, quantile in QUANTILES.items():
        stats[name] = [float(np.quantile(values, quantile))]
    return stats


def _replace_column(table: pa.Table, name: str, values) -> pa.Table:
    column_index = table.schema.get_field_index(name)
    if column_index < 0:
        raise KeyError(f"Column {name!r} not found.")
    field = table.schema.field(column_index)
    array = pa.array(values, type=field.type)
    return table.set_column(column_index, field, array)


def _rewrite_data_parquet(
    dataset_path: Path,
    target_fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    parquet_files = sorted((dataset_path / "data").glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No data parquet files found in {dataset_path}.")

    all_timestamps: list[np.ndarray] = []
    all_episode_indices: list[np.ndarray] = []
    for parquet_path in parquet_files:
        table = pq.read_table(parquet_path)
        frame_indices = np.asarray(
            table["frame_index"].to_numpy(),
            dtype=np.int64,
        ).reshape(-1)
        episode_indices = np.asarray(
            table["episode_index"].to_numpy(),
            dtype=np.int64,
        ).reshape(-1)
        timestamps = frame_indices.astype(np.float64) / target_fps

        table = _replace_column(
            table,
            "timestamp",
            timestamps.astype(np.float32),
        )
        pq.write_table(table, parquet_path, compression="zstd")
        all_timestamps.append(timestamps)
        all_episode_indices.append(episode_indices)

    return (
        np.concatenate(all_timestamps),
        np.concatenate(all_episode_indices),
    )


def _update_episode_stats(
    dataset_path: Path,
    timestamps: np.ndarray,
    episode_indices: np.ndarray,
) -> None:
    episode_files = sorted((dataset_path / "meta" / "episodes").glob("**/*.parquet"))
    if not episode_files:
        raise FileNotFoundError(
            f"No episode metadata parquet files found in {dataset_path}."
        )

    for parquet_path in episode_files:
        table = pq.read_table(parquet_path)
        metadata_episode_indices = np.asarray(
            table["episode_index"].to_numpy(),
            dtype=np.int64,
        ).reshape(-1)
        per_episode_stats = [
            _timestamp_stats(timestamps[episode_indices == episode_index])
            for episode_index in metadata_episode_indices
        ]

        for stat_name in ("min", "max", "mean", "std", "count", *QUANTILES):
            column_name = f"stats/timestamp/{stat_name}"
            if column_name not in table.column_names:
                raise KeyError(
                    f"Required timestamp stats column {column_name!r} not found "
                    f"in {parquet_path}."
                )
            values = [stats[stat_name] for stats in per_episode_stats]
            table = _replace_column(table, column_name, values)

        pq.write_table(table, parquet_path, compression="zstd")


def _update_json_metadata(
    dataset_path: Path,
    target_fps: float,
    timestamps: np.ndarray,
) -> None:
    info_path = dataset_path / "meta" / "info.json"
    info = _read_json(info_path)
    info["fps"] = (
        int(target_fps)
        if float(target_fps).is_integer()
        else float(target_fps)
    )
    _write_json(info_path, info)

    stats_path = dataset_path / "meta" / "stats.json"
    stats = _read_json(stats_path)
    stats["timestamp"] = _timestamp_stats(timestamps)
    _write_json(stats_path, stats)


def _load_episode_timestamps(dataset_path: Path) -> dict[int, np.ndarray]:
    result: dict[int, list[np.ndarray]] = {}
    for parquet_path in sorted((dataset_path / "data").glob("**/*.parquet")):
        table = pq.read_table(
            parquet_path,
            columns=["timestamp", "episode_index"],
        )
        timestamps = np.asarray(
            table["timestamp"].to_numpy(),
            dtype=np.float64,
        ).reshape(-1)
        episode_indices = np.asarray(
            table["episode_index"].to_numpy(),
            dtype=np.int64,
        ).reshape(-1)
        for episode_index in np.unique(episode_indices):
            result.setdefault(int(episode_index), []).append(
                timestamps[episode_indices == episode_index]
            )
    return {
        episode_index: np.concatenate(parts)
        for episode_index, parts in result.items()
    }


def _measured_hz(timestamps: np.ndarray) -> float:
    diffs = np.diff(timestamps)
    positive = diffs[np.isfinite(diffs) & (diffs > 0)]
    if positive.size == 0:
        return float("nan")
    return float(1.0 / np.median(positive))


def _validate_output(
    output_dataset: Path,
    target_fps: float,
    reference_dataset: Path | None,
    duration_tolerance_sec: float,
) -> None:
    output_episodes = _load_episode_timestamps(output_dataset)
    reference_episodes = (
        _load_episode_timestamps(reference_dataset)
        if reference_dataset is not None
        else None
    )

    print("validation:")
    for episode_index, timestamps in sorted(output_episodes.items()):
        measured_hz = _measured_hz(timestamps)
        if not np.isclose(measured_hz, target_fps, rtol=5e-5, atol=1e-5):
            raise ValueError(
                f"Episode {episode_index} measured frequency is {measured_hz}, "
                f"expected {target_fps}."
            )
        duration = float(timestamps[-1] - timestamps[0])
        line = (
            f"  episode={episode_index} frames={len(timestamps)} "
            f"duration={duration:.6f}s measured_hz={measured_hz:.3f}"
        )

        if reference_episodes is not None:
            if episode_index not in reference_episodes:
                raise ValueError(
                    f"Reference dataset is missing episode {episode_index}."
                )
            reference_timestamps = reference_episodes[episode_index]
            reference_duration = float(
                reference_timestamps[-1] - reference_timestamps[0]
            )
            duration_delta = duration - reference_duration
            line += (
                f" reference_duration={reference_duration:.6f}s "
                f"delta={duration_delta:+.6f}s"
            )
            if abs(duration_delta) > duration_tolerance_sec:
                raise ValueError(
                    f"Episode {episode_index} duration differs from the reference "
                    f"by {duration_delta:+.6f}s, exceeding tolerance "
                    f"{duration_tolerance_sec:.6f}s."
                )
        print(line)


def repair_dataset(
    input_dataset: Path,
    output_dataset: Path,
    target_fps: float,
    reference_dataset: Path | None,
    duration_tolerance_sec: float,
) -> None:
    input_dataset = input_dataset.expanduser().resolve()
    output_dataset = output_dataset.expanduser().resolve()
    reference_dataset = (
        reference_dataset.expanduser().resolve()
        if reference_dataset is not None
        else None
    )

    if not input_dataset.is_dir():
        raise FileNotFoundError(f"Input dataset not found: {input_dataset}")
    if target_fps <= 0:
        raise ValueError(f"target_fps must be positive, got {target_fps}.")
    if output_dataset.exists():
        raise FileExistsError(
            f"Output dataset already exists: {output_dataset}. "
            "Choose a new path so the source remains untouched."
        )

    print("copying:", input_dataset)
    print("to:", output_dataset)
    shutil.copytree(
        input_dataset,
        output_dataset,
        ignore=shutil.ignore_patterns("visualizations", "__pycache__"),
    )

    try:
        timestamps, episode_indices = _rewrite_data_parquet(
            output_dataset,
            target_fps,
        )
        _update_episode_stats(
            output_dataset,
            timestamps,
            episode_indices,
        )
        _update_json_metadata(
            output_dataset,
            target_fps,
            timestamps,
        )
        _validate_output(
            output_dataset,
            target_fps,
            reference_dataset,
            duration_tolerance_sec,
        )
    except Exception:
        shutil.rmtree(output_dataset)
        raise

    print("repaired_dataset:", output_dataset)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a repaired LeRobot v3 dataset with timestamps rebuilt from "
            "frame_index / target_fps."
        )
    )
    parser.add_argument(
        "--input-dataset",
        type=Path,
        default=DEFAULT_INPUT,
    )
    parser.add_argument(
        "--output-dataset",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    parser.add_argument("--target-fps", type=float, default=120.0)
    parser.add_argument(
        "--reference-dataset",
        type=Path,
        default=None,
        help="Optional image dataset used to compare per-episode durations.",
    )
    parser.add_argument(
        "--duration-tolerance-sec",
        type=float,
        default=0.2,
        help="Maximum allowed duration difference from the reference episode.",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    repair_dataset(
        input_dataset=args.input_dataset,
        output_dataset=args.output_dataset,
        target_fps=args.target_fps,
        reference_dataset=args.reference_dataset,
        duration_tolerance_sec=args.duration_tolerance_sec,
    )


if __name__ == "__main__":
    main()
