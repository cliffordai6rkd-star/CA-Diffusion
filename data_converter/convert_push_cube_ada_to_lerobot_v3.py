from __future__ import annotations

"""
Convert push_cube_ada raw episode folders into two LeRobot v3 datasets.

The image/state/action stream and the high-rate FT stream are written as
separate datasets so the training dataloader can align them by timestamp.

Example:
python data_converter/convert_push_cube_ada_to_lerobot_v3.py \
  --input-root data/push_cube_ada_29ep \
  --image-output-dir data/push_cube_ada_29ep_lerobot_v3_img \
  --ft-output-dir data/push_cube_ada_29ep_lerobot_v3_ft
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_converter.hirol_reader import load_bgr_image, load_rgb_image
from diffusion_policy.common.lerobot_v3_io import LeRobotV3Writer


DEFAULT_INPUT_ROOT = Path("data/push_cube_ada_29ep")
DEFAULT_CAMERA_MAP = "ee_cam_color=ee_cam_color,third_person_cam_color=third_person_cam_color"
AUTO_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
EE_NAMES = ("x", "y", "z", "qx", "qy", "qz", "qw")
JOINT_NAMES = tuple(f"joint_{idx}" for idx in range(1, 8))
FT_NAMES = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.3f}s"


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _write_json(path: Path, value: Mapping) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=4)
        file.write("\n")


def _list_episode_dirs(input_root: Path, max_episodes: int | None) -> list[Path]:
    episode_dirs = sorted(path for path in input_root.glob("episode_*") if path.is_dir())
    if max_episodes is not None:
        episode_dirs = episode_dirs[: int(max_episodes)]
    if not episode_dirs:
        raise FileNotFoundError(f"No episode_* folders found under: {input_root}")
    return episode_dirs


def _load_episode_records(episode_dir: Path) -> tuple[dict, dict, list[dict]]:
    path = episode_dir / "data.json"
    if not path.is_file():
        raise FileNotFoundError(f"data.json not found: {path}")
    payload = _read_json(path)
    records = payload.get("data")
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError(f"{path} must contain a non-empty 'data' list.")
    return payload.get("info") or {}, payload.get("text") or {}, records


def _load_ft_records(episode_dir: Path) -> list[dict]:
    path = episode_dir / "ee_ft_data.json"
    if not path.is_file():
        raise FileNotFoundError(f"ee_ft_data.json not found: {path}")
    payload = _read_json(path)
    records = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError(f"{path} must contain a non-empty FT data list.")
    return records


def _parse_camera_map(raw: str) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            source, target = part.split("=", maxsplit=1)
        else:
            source = target = part
        source = source.strip()
        target = target.strip()
        if not source or not target:
            raise ValueError(f"Invalid camera map entry: {part!r}")
        result.append((source, target))
    if not result:
        raise ValueError("camera map must contain at least one camera.")
    return result


def _first_record_cameras(records: Sequence[dict]) -> set[str]:
    for record in records:
        colors = record.get("colors") or {}
        if isinstance(colors, dict) and colors:
            return set(colors.keys())
    return set()


def _infer_image_shape(episode_dirs: Sequence[Path], camera_map: Sequence[tuple[str, str]]) -> tuple[int, int, int]:
    for episode_dir in episode_dirs:
        _, _, records = _load_episode_records(episode_dir)
        for record in records:
            colors = record.get("colors") or {}
            for source_key, _ in camera_map:
                entry = colors.get(source_key) or {}
                rel_path = entry.get("path")
                if not rel_path:
                    continue
                image_path = episode_dir / rel_path
                if image_path.is_file():
                    return load_rgb_image(image_path).shape
    raise RuntimeError("Could not infer image shape from any mapped camera image.")


def _positive_diffs(timestamps: Sequence[float]) -> np.ndarray:
    values = np.asarray(timestamps, dtype=np.float64)
    diffs = np.diff(values)
    return diffs[np.isfinite(diffs) & (diffs > 0)]


def _infer_fps_from_episodes(
    episode_dirs: Sequence[Path],
    *,
    stream: str,
    timestamp_camera: str | None = None,
) -> int:
    for episode_dir in episode_dirs:
        if stream == "ft":
            timestamps = [
                float(record["time_stamp"])
                for record in _load_ft_records(episode_dir)
            ]
        else:
            _, _, records = _load_episode_records(episode_dir)
            timestamps = [
                _image_timestamp(record, timestamp_camera)
                for record in records
            ]
        diffs = _positive_diffs(timestamps)
        if diffs.size > 0:
            return max(1, int(round(1.0 / float(np.median(diffs)))))
    return 30 if stream == "image" else 200


def _timestamp_stats(values: np.ndarray) -> dict[str, list[float | int]]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot compute timestamp stats for an empty array.")
    result: dict[str, list[float | int]] = {
        "min": [float(np.min(values))],
        "max": [float(np.max(values))],
        "mean": [float(np.mean(values))],
        "std": [float(np.std(values))],
        "count": [int(values.size)],
    }
    for name, quantile in (
        ("q01", 0.01),
        ("q10", 0.10),
        ("q50", 0.50),
        ("q90", 0.90),
        ("q99", 0.99),
    ):
        result[name] = [float(np.quantile(values, quantile))]
    return result


def _replace_column(table: pa.Table, name: str, values) -> pa.Table:
    column_index = table.schema.get_field_index(name)
    if column_index < 0:
        raise KeyError(f"Column {name!r} not found in parquet table.")
    field = table.schema.field(column_index)
    return table.set_column(column_index, field, pa.array(values, type=field.type))


def _replace_column_with_type(
    table: pa.Table,
    name: str,
    values,
    arrow_type: pa.DataType,
) -> pa.Table:
    column_index = table.schema.get_field_index(name)
    if column_index < 0:
        raise KeyError(f"Column {name!r} not found in parquet table.")
    field = pa.field(name, arrow_type)
    return table.set_column(column_index, field, pa.array(values, type=arrow_type))


def _patch_timestamp_metadata(
    dataset_path: Path,
    timestamps: np.ndarray,
    episode_indices: np.ndarray,
) -> None:
    info_path = dataset_path / "meta" / "info.json"
    info = _read_json(info_path)
    if "features" in info and "timestamp" in info["features"]:
        info["features"]["timestamp"]["dtype"] = "float64"
    _write_json(info_path, info)

    stats_path = dataset_path / "meta" / "stats.json"
    if stats_path.is_file():
        stats = _read_json(stats_path)
        stats["timestamp"] = _timestamp_stats(timestamps)
        _write_json(stats_path, stats)

    episode_files = sorted((dataset_path / "meta" / "episodes").glob("**/*.parquet"))
    for parquet_path in episode_files:
        table = pq.read_table(parquet_path)
        if "episode_index" not in table.column_names:
            continue
        metadata_episode_indices = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
        for stat_name in ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"):
            column_name = f"stats/timestamp/{stat_name}"
            if column_name not in table.column_names:
                continue
            values = [
                _timestamp_stats(timestamps[episode_indices == int(episode_index)])[stat_name]
                for episode_index in metadata_episode_indices
            ]
            table = _replace_column(table, column_name, values)
        pq.write_table(table, parquet_path, compression="zstd")


def _patch_dataset_timestamps(dataset_path: Path, raw_timestamps: Sequence[float]) -> None:
    raw = np.asarray(raw_timestamps, dtype=np.float64).reshape(-1)
    offset = 0
    all_episode_indices: list[np.ndarray] = []
    for parquet_path in sorted((dataset_path / "data").glob("**/*.parquet")):
        table = pq.read_table(parquet_path)
        count = table.num_rows
        part = raw[offset : offset + count]
        if part.shape[0] != count:
            raise ValueError(
                f"Timestamp count mismatch while patching {parquet_path}: "
                f"need {count}, have {part.shape[0]}."
            )
        table = _replace_column_with_type(table, "timestamp", part, pa.float64())
        pq.write_table(table, parquet_path, compression="zstd")
        all_episode_indices.append(np.asarray(table["episode_index"].to_numpy(), dtype=np.int64))
        offset += count
    if offset != raw.shape[0]:
        raise ValueError(
            f"Unused timestamps while patching {dataset_path}: "
            f"used {offset}, total {raw.shape[0]}."
        )
    _patch_timestamp_metadata(
        dataset_path,
        timestamps=raw,
        episode_indices=np.concatenate(all_episode_indices),
    )


def _prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {path}. Use --overwrite to replace it."
            )
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def _as_float_vector(value, length: int, fill_value: float = np.nan) -> np.ndarray:
    if isinstance(value, list) and len(value) == length:
        return np.asarray(value, dtype=np.float32)
    return np.full((length,), fill_value, dtype=np.float32)


def _as_float_scalar_array(value, fill_value: float) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        array = np.asarray([], dtype=np.float32)
    if array.size == 1 and np.isfinite(array[0]):
        return array.astype(np.float32)
    return np.asarray([fill_value], dtype=np.float32)


def _pose7_to_homogeneous(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float32).reshape(7)
    matrix = np.eye(4, dtype=np.float32)
    if not np.all(np.isfinite(pose)):
        matrix[:] = np.nan
        return matrix

    x, y, z, qx, qy, qz, qw = [float(value) for value in pose]
    norm = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    if norm <= 0.0 or not np.isfinite(norm):
        matrix[:] = np.nan
        return matrix
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    matrix[:3, :3] = np.asarray(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float32,
    )
    matrix[:3, 3] = np.asarray([x, y, z], dtype=np.float32)
    return matrix


def _first_mapping_value(mapping: Mapping | None) -> Mapping:
    if not isinstance(mapping, Mapping) or not mapping:
        return {}
    if "single" in mapping:
        return mapping["single"] or {}
    return next(iter(mapping.values())) or {}


def _image_timestamp(record: Mapping, camera_key: str | None) -> float:
    colors = record.get("colors") or {}
    if camera_key and isinstance(colors.get(camera_key), Mapping):
        return float(colors[camera_key].get("time_stamp", np.nan))
    for entry in colors.values():
        if isinstance(entry, Mapping) and "time_stamp" in entry:
            return float(entry["time_stamp"])
    return float("nan")


def _missing_cameras_for_record(
    episode_dir: Path,
    record: Mapping,
    camera_map: Sequence[tuple[str, str]],
) -> list[tuple[str, str | None]]:
    colors = record.get("colors") or {}
    missing = []
    for source_key, _ in camera_map:
        entry = colors.get(source_key) or {}
        rel_path = entry.get("path") if isinstance(entry, Mapping) else None
        image_path = episode_dir / rel_path if rel_path else None
        if not image_path or not image_path.is_file():
            missing.append((source_key, rel_path))
    return missing


def _task_text(text_payload: Mapping) -> str:
    return str(
        text_payload.get("task")
        or text_payload.get("description")
        or text_payload.get("instruction")
        or ""
    )


def _build_image_features(
    image_shape: Sequence[int],
    camera_map: Sequence[tuple[str, str]],
) -> dict[str, dict]:
    features: dict[str, dict] = {
        "timestamp": {"dtype": "float64", "shape": (1,), "names": None},
        "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
        "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
        "index": {"dtype": "int64", "shape": (1,), "names": None},
        "task_index": {"dtype": "int64", "shape": (1,), "names": None},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
        "observation.state": {
            "dtype": "float32",
            "shape": (15,),
            "names": [*EE_NAMES, *JOINT_NAMES, "gripper"],
        },
        "observation.ee_state.ee_pose": {
            "dtype": "float32",
            "shape": (4, 4),
            "names": ["row", "col"],
        },
        "observation.ee_state.ee_pose_7d": {
            "dtype": "float32",
            "shape": (7,),
            "names": EE_NAMES,
        },
        "observation.joint": {
            "dtype": "float32",
            "shape": (7,),
            "names": JOINT_NAMES,
        },
        "observation.ee_state.gripper": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["gripper"],
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": [*EE_NAMES, "gripper"],
        },
        "action.ee_pose": {
            "dtype": "float32",
            "shape": (4, 4),
            "names": ["row", "col"],
        },
        "action.ee_pose_7d": {
            "dtype": "float32",
            "shape": (7,),
            "names": EE_NAMES,
        },
        "action.joint": {
            "dtype": "float32",
            "shape": (7,),
            "names": JOINT_NAMES,
        },
        "action.gripper_state": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["gripper"],
        },
    }
    for _, target_key in camera_map:
        feature_key = f"observation.images.{target_key}"
        features[feature_key] = {
            "dtype": "video",
            "shape": tuple(image_shape),
            "names": ["height", "width", "channels"],
            "video_info": {
                "video.fps": None,
                "video.codec": "mp4v",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    return features


def _build_ft_features() -> dict[str, dict]:
    return {
        "timestamp": {"dtype": "float64", "shape": (1,), "names": None},
        "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
        "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
        "index": {"dtype": "int64", "shape": (1,), "names": None},
        "task_index": {"dtype": "int64", "shape": (1,), "names": None},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
        "observation.ft": {
            "dtype": "float32",
            "shape": (6,),
            "names": FT_NAMES,
        },
    }


def _image_frame_from_record(
    *,
    episode_dir: Path,
    record: Mapping,
    camera_map: Sequence[tuple[str, str]],
    image_shape: tuple[int, int, int],
    image_color_space: str,
    missing_policy: str,
    missing_gripper_value: float,
) -> tuple[dict[str, object], float]:
    colors = record.get("colors") or {}
    image_loader = load_bgr_image if image_color_space == "bgr" else load_rgb_image
    frame: dict[str, object] = {}

    primary_timestamp = _image_timestamp(record, camera_map[0][0])
    for source_key, target_key in camera_map:
        feature_key = f"observation.images.{target_key}"
        entry = colors.get(source_key) or {}
        rel_path = entry.get("path") if isinstance(entry, Mapping) else None
        image_path = episode_dir / rel_path if rel_path else None
        exists = bool(image_path and image_path.is_file())
        if exists:
            frame[feature_key] = image_loader(image_path)
        elif missing_policy == "error":
            raise FileNotFoundError(
                f"Missing camera image for {episode_dir.name}, camera={source_key}, path={rel_path}"
            )
        elif missing_policy == "zeros":
            frame[feature_key] = np.zeros(image_shape, dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported missing_policy={missing_policy!r}")

    joint_state = _first_mapping_value(record.get("joint_states") or {})
    ee_state = _first_mapping_value(record.get("ee_states") or {})
    action_state = _first_mapping_value(record.get("actions") or {})

    ee_pose = _as_float_vector(ee_state.get("pose"), 7)
    joint = _as_float_vector(joint_state.get("position"), 7)
    gripper = _as_float_scalar_array(
        (_first_mapping_value(record.get("tools") or {})).get("position", np.nan),
        fill_value=missing_gripper_value,
    )

    action_ee = _as_float_vector((action_state.get("ee") or {}).get("pose"), 7)
    action_joint = _as_float_vector((action_state.get("joint") or {}).get("position"), 7)
    action_gripper = _as_float_scalar_array(
        (action_state.get("tool") or {}).get("position", np.nan),
        fill_value=missing_gripper_value,
    )

    frame["observation.state"] = np.concatenate([ee_pose, joint, gripper], axis=0).astype(np.float32)
    frame["observation.ee_state.ee_pose"] = _pose7_to_homogeneous(ee_pose)
    frame["observation.ee_state.ee_pose_7d"] = ee_pose.astype(np.float32, copy=False)
    frame["observation.joint"] = joint.astype(np.float32, copy=False)
    frame["observation.ee_state.gripper"] = gripper
    frame["action"] = np.concatenate([action_ee, action_gripper], axis=0).astype(np.float32)
    frame["action.ee_pose"] = _pose7_to_homogeneous(action_ee)
    frame["action.ee_pose_7d"] = action_ee.astype(np.float32, copy=False)
    frame["action.joint"] = action_joint.astype(np.float32, copy=False)
    frame["action.gripper_state"] = action_gripper
    return frame, primary_timestamp


def _ft_frame_from_record(record: Mapping) -> tuple[dict[str, object], float]:
    values = record.get("ft_data")
    if not isinstance(values, list) or len(values) != 6:
        raise ValueError(f"Invalid ft_data record: {record!r}")
    timestamp = float(record["time_stamp"])
    return {
        "observation.ft": np.asarray(values, dtype=np.float32),
    }, timestamp


def convert_dataset(
    *,
    input_root: Path,
    image_output_dir: Path,
    ft_output_dir: Path,
    camera_map: Sequence[tuple[str, str]],
    missing_policy: str,
    image_fps: int | None,
    ft_fps: int | None,
    robot_type: str,
    use_videos: bool,
    overwrite: bool,
    max_episodes: int | None,
    missing_gripper_value: float,
) -> None:
    input_root = input_root.expanduser().resolve()
    image_output_dir = image_output_dir.expanduser().resolve()
    ft_output_dir = ft_output_dir.expanduser().resolve()
    if missing_policy not in {"error", "skip", "zeros"}:
        raise ValueError("missing_policy must be 'error', 'skip', or 'zeros'.")

    episode_dirs = _list_episode_dirs(input_root, max_episodes=max_episodes)
    _, _, first_records = _load_episode_records(episode_dirs[0])
    missing_cameras = [key for key, _ in camera_map if key not in _first_record_cameras(first_records)]
    if missing_cameras:
        raise ValueError(
            f"Camera map references missing camera(s): {missing_cameras}. "
            f"Available cameras: {sorted(_first_record_cameras(first_records))}"
        )

    image_shape = _infer_image_shape(episode_dirs, camera_map)
    if image_fps is None:
        image_fps = _infer_fps_from_episodes(
            episode_dirs,
            stream="image",
            timestamp_camera=camera_map[0][0],
        )
    if ft_fps is None:
        ft_fps = _infer_fps_from_episodes(episode_dirs, stream="ft")

    _prepare_output(image_output_dir, overwrite=overwrite)
    _prepare_output(ft_output_dir, overwrite=overwrite)

    image_video_keys = [f"observation.images.{target_key}" for _, target_key in camera_map]
    image_writer = LeRobotV3Writer(
        root=str(image_output_dir),
        fps=int(image_fps),
        features=_build_image_features(image_shape=image_shape, camera_map=camera_map),
        video_keys=image_video_keys if use_videos else [],
        robot_type=robot_type,
        image_color_space="bgr" if use_videos else "rgb",
    )
    ft_writer = LeRobotV3Writer(
        root=str(ft_output_dir),
        fps=int(ft_fps),
        features=_build_ft_features(),
        video_keys=[],
        robot_type=robot_type,
        image_color_space="rgb",
    )

    image_timestamps: list[float] = []
    ft_timestamps: list[float] = []
    task_to_index: dict[str, int] = {}
    start_time = time.perf_counter()
    print(f"input_root={input_root}")
    print(f"episodes={len(episode_dirs)} image_fps={image_fps} ft_fps={ft_fps}")
    print(f"image_output_dir={image_output_dir}")
    print(f"ft_output_dir={ft_output_dir}")

    try:
        for episode_index, episode_dir in enumerate(episode_dirs):
            episode_start = time.perf_counter()
            _, text_payload, records = _load_episode_records(episode_dir)
            ft_records = _load_ft_records(episode_dir)
            task_text = _task_text(text_payload)
            if task_text not in task_to_index:
                task_to_index[task_text] = len(task_to_index)

            skipped_image_frames = 0
            for record in records:
                missing_images = _missing_cameras_for_record(
                    episode_dir,
                    record,
                    camera_map,
                )
                if missing_images and missing_policy == "skip":
                    skipped_image_frames += 1
                    continue
                frame, timestamp = _image_frame_from_record(
                    episode_dir=episode_dir,
                    record=record,
                    camera_map=camera_map,
                    image_shape=image_shape,
                    image_color_space="bgr" if use_videos else "rgb",
                    missing_policy=missing_policy,
                    missing_gripper_value=missing_gripper_value,
                )
                image_writer.add_frame(frame)
                image_timestamps.append(timestamp)
            written_image_frames = len(records) - skipped_image_frames
            if written_image_frames <= 0:
                raise ValueError(
                    f"{episode_dir.name} has no image frames after applying "
                    f"missing_policy={missing_policy!r}."
                )
            image_writer.save_episode(task=task_text)

            for record in ft_records:
                frame, timestamp = _ft_frame_from_record(record)
                ft_writer.add_frame(frame)
                ft_timestamps.append(timestamp)
            ft_writer.save_episode(task=task_text)

            elapsed = time.perf_counter() - episode_start
            total_elapsed = time.perf_counter() - start_time
            print(
                f"[{episode_index + 1}/{len(episode_dirs)}] {episode_dir.name} "
                f"image_frames={written_image_frames}/{len(records)} "
                f"skipped_image_frames={skipped_image_frames} "
                f"ft_frames={len(ft_records)} "
                f"episode_elapsed={_format_seconds(elapsed)} "
                f"total_elapsed={_format_seconds(total_elapsed)}",
                flush=True,
            )

        image_writer.finalize()
        ft_writer.finalize()
        _patch_dataset_timestamps(image_output_dir, image_timestamps)
        _patch_dataset_timestamps(ft_output_dir, ft_timestamps)
    except Exception:
        for writer in (image_writer, ft_writer):
            try:
                writer.finalize()
            except Exception:
                pass
        raise

    print("done")
    print(f"image_dataset={image_output_dir}")
    print(f"ft_dataset={ft_output_dir}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert push_cube_ada raw episodes to two LeRobot v3 datasets: "
            "one image/state/action dataset and one high-rate FT dataset."
        )
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument(
        "--image-output-dir",
        type=Path,
        default=None,
        help="Output image/state/action LeRobot v3 directory.",
    )
    parser.add_argument(
        "--ft-output-dir",
        type=Path,
        default=None,
        help="Output FT-only LeRobot v3 directory.",
    )
    parser.add_argument(
        "--camera-map",
        default=DEFAULT_CAMERA_MAP,
        help="Comma-separated source=target camera map.",
    )
    parser.add_argument(
        "--missing-policy",
        choices=("error", "skip", "zeros"),
        default="skip",
        help="How to handle missing camera images.",
    )
    parser.add_argument("--image-fps", type=int, default=None)
    parser.add_argument("--ft-fps", type=int, default=None)
    parser.add_argument("--robot-type", default="fr3")
    parser.add_argument(
        "--no-videos",
        action="store_true",
        help="Store image arrays in parquet instead of MP4 videos.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output directories before writing.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Debug option: convert only the first N episodes.",
    )
    parser.add_argument(
        "--missing-gripper-value",
        type=float,
        default=0.0,
        help="Value used when gripper/tool state is absent in the raw JSON.",
    )
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    input_root = args.input_root.expanduser().resolve()
    image_output_dir = args.image_output_dir
    if image_output_dir is None:
        image_output_dir = input_root.with_name(f"{input_root.name}_lerobot_v3_img")
    ft_output_dir = args.ft_output_dir
    if ft_output_dir is None:
        ft_output_dir = input_root.with_name(f"{input_root.name}_lerobot_v3_ft")

    convert_dataset(
        input_root=input_root,
        image_output_dir=image_output_dir,
        ft_output_dir=ft_output_dir,
        camera_map=_parse_camera_map(args.camera_map),
        missing_policy=args.missing_policy,
        image_fps=args.image_fps,
        ft_fps=args.ft_fps,
        robot_type=args.robot_type,
        use_videos=not args.no_videos,
        overwrite=args.overwrite,
        max_episodes=args.max_episodes,
        missing_gripper_value=float(args.missing_gripper_value),
    )


if __name__ == "__main__":
    main()
