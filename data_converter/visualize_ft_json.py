from __future__ import annotations

"""
Visualize six-axis force/torque data stored in an episode JSON file.

Example:
python data_converter/visualize_ft_json.py \
  --input data/push_cube_ada_29ep/episode_0001/ee_ft_data.json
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


DEFAULT_INPUT = Path("data/push_cube_ada_29ep/episode_0001/ee_ft_data.json")
FT_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
FT_UNITS = ("Force", "Force", "Force", "Torque", "Torque", "Torque")


def _load_ft_json(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"FT JSON not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, dict):
        records = payload.get("data")
    else:
        records = payload
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("Expected a non-empty JSON list or a dict with key 'data'.")

    ids = []
    timestamps = []
    ft_rows = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} must be a JSON object.")
        ft_data = record.get("ft_data")
        if not isinstance(ft_data, list) or len(ft_data) != 6:
            raise ValueError(
                f"Record {index} must contain ft_data with six values, got {ft_data!r}."
            )
        ids.append(int(record.get("id", index)))
        timestamps.append(float(record["time_stamp"]))
        ft_rows.append([float(value) for value in ft_data])

    ids_array = np.asarray(ids, dtype=np.int64)
    timestamps_array = np.asarray(timestamps, dtype=np.float64)
    ft_array = np.asarray(ft_rows, dtype=np.float64)
    if not np.all(np.isfinite(ft_array)):
        raise ValueError("FT data contains non-finite values.")
    if not np.all(np.isfinite(timestamps_array)):
        raise ValueError("Timestamps contain non-finite values.")
    return ids_array, timestamps_array, ft_array


def _estimate_frequency(timestamps: np.ndarray) -> tuple[float | None, float | None]:
    diffs = np.diff(timestamps)
    positive_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if positive_diffs.size == 0:
        return None, None
    median_dt = float(np.median(positive_diffs))
    return median_dt, 1.0 / median_dt


def _select_rows(
    ids: np.ndarray,
    timestamps: np.ndarray,
    ft: np.ndarray,
    start_sec: float | None,
    end_sec: float | None,
    max_points: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.ones(len(ft), dtype=bool)
    relative_time = timestamps - timestamps[0]
    if start_sec is not None:
        mask &= relative_time >= float(start_sec)
    if end_sec is not None:
        mask &= relative_time <= float(end_sec)
    selected = np.flatnonzero(mask)
    if selected.size == 0:
        raise ValueError("No FT samples remain after applying the time range.")

    if max_points is not None and max_points > 0 and selected.size > max_points:
        selected = selected[
            np.linspace(0, selected.size - 1, max_points).round().astype(np.int64)
        ]

    return ids[selected], timestamps[selected], ft[selected]


def _x_values(
    *,
    ids: np.ndarray,
    timestamps: np.ndarray,
    x_axis: str,
) -> tuple[np.ndarray, str]:
    if x_axis == "relative_time":
        x = timestamps - timestamps[0]
        x_label = "Time from first sample (s)"
    elif x_axis == "timestamp":
        x = timestamps
        x_label = "Timestamp (s)"
    else:
        x = ids
        x_label = "Sample id"
    return x, x_label


def _plot_combined_ft(
    *,
    ids: np.ndarray,
    timestamps: np.ndarray,
    ft: np.ndarray,
    input_path: Path,
    output_path: Path,
    x_axis: str,
    dpi: int,
    show: bool,
) -> None:
    x, x_label = _x_values(ids=ids, timestamps=timestamps, x_axis=x_axis)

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
        axes[0].plot(x, ft[:, channel], linewidth=0.9, label=label)
    axes[0].set_ylabel("Force")
    axes[0].set_title("Force channels")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", ncol=3)

    for channel, label in enumerate(FT_LABELS[3:], start=3):
        axes[1].plot(x, ft[:, channel], linewidth=0.9, label=label)
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel("Torque")
    axes[1].set_title("Torque channels")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", ncol=3)

    duration = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    fig.suptitle(
        f"{input_path} | samples={len(ft)} | duration={duration:.3f}s | "
        f"{frequency_text}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


def _plot_single_channel(
    *,
    ids: np.ndarray,
    timestamps: np.ndarray,
    values: np.ndarray,
    channel_label: str,
    y_label: str,
    input_path: Path,
    output_path: Path,
    x_axis: str,
    dpi: int,
    show: bool,
) -> None:
    x, x_label = _x_values(ids=ids, timestamps=timestamps, x_axis=x_axis)
    median_dt, measured_hz = _estimate_frequency(timestamps)
    frequency_text = "unknown frequency"
    if measured_hz is not None:
        frequency_text = f"median dt={median_dt:.6f}s, measured={measured_hz:.2f}Hz"

    fig, ax = plt.subplots(figsize=(14, 4), constrained_layout=True)
    ax.plot(x, values, linewidth=0.9, label=channel_label)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(
        f"{channel_label} | {input_path.name} | samples={len(values)} | "
        f"{frequency_text}"
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


def _plot_channel_files(
    *,
    ids: np.ndarray,
    timestamps: np.ndarray,
    ft: np.ndarray,
    input_path: Path,
    output_dir: Path,
    x_axis: str,
    dpi: int,
    show: bool,
) -> list[Path]:
    output_paths = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for channel, label in enumerate(FT_LABELS):
        output_path = output_dir / f"{label}.png"
        _plot_single_channel(
            ids=ids,
            timestamps=timestamps,
            values=ft[:, channel],
            channel_label=label,
            y_label=FT_UNITS[channel],
            input_path=input_path,
            output_path=output_path,
            x_axis=x_axis,
            dpi=dpi,
            show=show,
        )
        output_paths.append(output_path)
    return output_paths


def _print_summary(
    ids: np.ndarray,
    timestamps: np.ndarray,
    ft: np.ndarray,
    output_dir: Path,
) -> None:
    median_dt, measured_hz = _estimate_frequency(timestamps)
    duration = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    print(
        f"samples={len(ft)} id=[{ids[0]}, {ids[-1]}] "
        f"time=[{timestamps[0]:.6f}, {timestamps[-1]:.6f}] "
        f"duration={duration:.6f}s "
        f"median_dt={median_dt if median_dt is not None else float('nan'):.9f}s "
        f"measured_hz={measured_hz if measured_hz is not None else float('nan'):.3f} "
        f"output_dir={output_dir}"
    )
    for channel, label in enumerate(FT_LABELS):
        values = ft[:, channel]
        print(
            f"  {label}: min={np.min(values):.6f} max={np.max(values):.6f} "
            f"mean={np.mean(values):.6f} std={np.std(values):.6f}"
        )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize an ee_ft_data.json file with six-axis FT samples."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to ee_ft_data.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for per-channel PNG files. Defaults to <input stem>_plots beside the JSON.",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Also save a combined force/torque overview plot in the output directory.",
    )
    parser.add_argument(
        "--x-axis",
        choices=("relative_time", "timestamp", "id"),
        default="relative_time",
    )
    parser.add_argument("--start-sec", type=float, default=None)
    parser.add_argument("--end-sec", type=float, default=None)
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional plotting-only downsampling limit.",
    )
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively in addition to saving it.",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = input_path.with_name(f"{input_path.stem}_plots")
    output_dir = output_dir.expanduser().resolve()

    ids, timestamps, ft = _load_ft_json(input_path)
    ids, timestamps, ft = _select_rows(
        ids=ids,
        timestamps=timestamps,
        ft=ft,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        max_points=args.max_points,
    )
    output_paths = _plot_channel_files(
        ids=ids,
        timestamps=timestamps,
        ft=ft,
        input_path=input_path,
        output_dir=output_dir,
        x_axis=args.x_axis,
        dpi=args.dpi,
        show=args.show,
    )
    if args.combined:
        combined_path = output_dir / "combined_ft.png"
        _plot_combined_ft(
            ids=ids,
            timestamps=timestamps,
            ft=ft,
            input_path=input_path,
            output_path=combined_path,
            x_axis=args.x_axis,
            dpi=args.dpi,
            show=args.show,
        )
        output_paths.append(combined_path)
    _print_summary(ids, timestamps, ft, output_dir)
    for output_path in output_paths:
        print(f"saved={output_path}")


if __name__ == "__main__":
    main()
