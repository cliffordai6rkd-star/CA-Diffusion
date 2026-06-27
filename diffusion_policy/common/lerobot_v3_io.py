import os
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import cv2
import numpy as np

OFFICIAL_AUTO_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def _path(path_like) -> Path:
    return Path(os.path.expanduser(str(path_like)))


def _import_lerobot_dataset():
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            try:
                from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
            except ImportError:
                raise ImportError(
                    "Official LeRobot is required for LeRobot v3 IO. "
                    "Install a LeRobot release that provides lerobot.datasets.LeRobotDataset."
                ) from exc
    return LeRobotDataset


def _try_import_lerobot_dataset():
    try:
        return _import_lerobot_dataset()
    except ImportError:
        return None


def _repo_id_from_root(root: Path, repo_id: Optional[str] = None) -> str:
    if repo_id:
        return repo_id
    return root.name or "local_lerobot_dataset"


def _feature_spec_for_lerobot(features: Mapping[str, Mapping], use_videos: bool) -> OrderedDict:
    converted = OrderedDict()
    for key, spec in features.items():
        if key in OFFICIAL_AUTO_FEATURES:
            continue
        spec_dict = dict(spec)
        if spec_dict.get("dtype") == "video" and not use_videos:
            spec_dict["dtype"] = "image"
        if "video_info" in spec_dict and "info" not in spec_dict:
            spec_dict["info"] = spec_dict.pop("video_info")
        converted[key] = spec_dict
    return converted


class LeRobotV3Writer:
    """Small project wrapper around official lerobot.datasets.LeRobotDataset.create."""

    def __init__(
        self,
        root: str,
        fps: int,
        features: Mapping[str, Mapping],
        video_keys: Sequence[str],
        robot_type: str = "unknown",
        codec: str = "h264",
        image_color_space: str = "rgb",
        repo_id: Optional[str] = None,
    ):
        LeRobotDataset = _import_lerobot_dataset()
        self.root = _path(root)
        self.image_color_space = str(image_color_space).lower()
        if self.image_color_space not in {"rgb", "bgr"}:
            raise ValueError(f"Unsupported image_color_space={image_color_space!r}")

        if self.root.exists() and not any(self.root.iterdir()):
            self.root.rmdir()
        elif self.root.exists():
            raise FileExistsError(
                f"Output directory already exists and is not empty: {self.root}. "
                "Choose a new --output-dir or remove the old converted dataset first."
            )

        use_videos = bool(video_keys)
        self.features = _feature_spec_for_lerobot(features, use_videos=use_videos)
        vcodec = "h264" if codec in {"mp4v", "avc1"} else codec
        create_kwargs = dict(
            repo_id=_repo_id_from_root(self.root, repo_id),
            root=self.root,
            fps=int(fps),
            features=self.features,
            robot_type=str(robot_type or "unknown"),
            use_videos=use_videos,
            vcodec=vcodec,
        )
        try:
            self.dataset = LeRobotDataset.create(**create_kwargs)
        except TypeError as exc:
            if "vcodec" not in str(exc):
                raise
            create_kwargs.pop("vcodec")
            self.dataset = LeRobotDataset.create(**create_kwargs)

    def add_frame(self, frame: Mapping[str, object]) -> None:
        lerobot_frame = {}
        for key, value in frame.items():
            if key in OFFICIAL_AUTO_FEATURES or key not in self.features:
                continue
            spec = self.features[key]
            if spec.get("dtype") in {"video", "image"} and self.image_color_space == "bgr":
                value = cv2.cvtColor(np.asarray(value), cv2.COLOR_BGR2RGB)
            lerobot_frame[key] = value

        if "next.done" in self.features and "next.done" not in lerobot_frame:
            lerobot_frame["next.done"] = np.asarray([False], dtype=np.bool_)
        lerobot_frame.setdefault("task", "")
        self.dataset.add_frame(lerobot_frame)

    def save_episode(self, task: Optional[str] = None) -> None:
        episode_buffer = getattr(self.dataset, "episode_buffer", None)
        if episode_buffer is None and getattr(self.dataset, "writer", None) is not None:
            episode_buffer = getattr(self.dataset.writer, "episode_buffer", None)
        if episode_buffer is not None and episode_buffer.get("size", 0) > 0:
            if "next.done" in episode_buffer:
                episode_buffer["next.done"][-1] = np.asarray([True], dtype=np.bool_)
            if task is not None and "task" in episode_buffer:
                episode_buffer["task"] = [task for _ in episode_buffer["task"]]
        self.dataset.save_episode()

    def finalize(self) -> None:
        self.dataset.finalize()


class LeRobotV3Dataset:
    """Read LeRobot v3 datasets through the official LeRobotDataset API."""

    def __init__(
        self,
        root: str,
        repo_id: Optional[str] = None,
        local_files_only: bool = True,
        video_backend: Optional[str] = None,
    ):
        self.root = _path(root)
        if local_files_only:
            missing = [
                rel_path
                for rel_path in ("meta/info.json", "data")
                if not (self.root / rel_path).exists()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Local LeRobot dataset is incomplete at {self.root}. Missing: {missing}"
                )

        LeRobotDataset = _try_import_lerobot_dataset()
        self.dataset = None
        self._local_table = None
        self._local_columns = None
        self._local_episodes_table = None
        if LeRobotDataset is None:
            self._init_local_parquet_reader()
        else:
            self.dataset = LeRobotDataset(
                repo_id=_repo_id_from_root(self.root, repo_id),
                root=self.root,
                video_backend=video_backend,
                download_videos=True,
            )
            self.info = getattr(self.dataset.meta, "info", None)
            self.features = OrderedDict((key, dict(value)) for key, value in self.dataset.features.items())
            self.video_keys = list(getattr(self.dataset.meta, "video_keys", []))
            self.fps = int(self.dataset.fps)
            self.length = len(self.dataset)
            self.episode_data_index = self._build_episode_data_index()
            self.episode_tasks = self._build_episode_tasks()

    def __len__(self) -> int:
        return self.length

    def close(self) -> None:
        return None

    @property
    def uses_local_parquet_reader(self) -> bool:
        return self._local_table is not None

    def _build_episode_data_index(self) -> Dict[str, List[int]]:
        episodes = getattr(self.dataset.meta, "episodes", None)
        if episodes is None:
            raise KeyError("LeRobot dataset metadata does not expose episodes.")
        starts = []
        stops = []
        for episode in episodes:
            if "dataset_from_index" not in episode or "dataset_to_index" not in episode:
                raise KeyError(
                    "Episode metadata is missing official dataset_from_index/dataset_to_index fields."
                )
            starts.append(int(episode["dataset_from_index"]))
            stops.append(int(episode["dataset_to_index"]))
        return {"from": starts, "to": stops}

    def _init_local_parquet_reader(self) -> None:
        import pandas as pd

        info_path = self.root / "meta" / "info.json"
        with info_path.open("r", encoding="utf-8") as f:
            self.info = json.load(f)

        parquet_paths = sorted((self.root / "data").glob("**/*.parquet"))
        if not parquet_paths:
            raise FileNotFoundError(f"No parquet files found under {self.root / 'data'}.")

        tables = [pd.read_parquet(path) for path in parquet_paths]
        self._local_table = pd.concat(tables, ignore_index=True) if len(tables) > 1 else tables[0]
        self._local_columns = set(self._local_table.columns)
        episode_paths = sorted((self.root / "meta" / "episodes").glob("**/*.parquet"))
        if episode_paths:
            episode_tables = [pd.read_parquet(path) for path in episode_paths]
            self._local_episodes_table = (
                pd.concat(episode_tables, ignore_index=True)
                if len(episode_tables) > 1
                else episode_tables[0]
            )
            self._local_episodes_table = self._local_episodes_table.sort_values(
                "dataset_from_index"
            ).reset_index(drop=True)
        self.features = OrderedDict(
            (key, dict(value))
            for key, value in self.info.get("features", {}).items()
        )
        self.video_keys = [
            key for key, spec in self.features.items()
            if spec.get("dtype") == "video"
        ]
        self.fps = int(self.info.get("fps", 0))
        self.length = len(self._local_table)
        self.episode_data_index = self._build_local_episode_data_index()
        self.episode_tasks = ["" for _ in self.episode_data_index["from"]]

    def _build_local_episode_data_index(self) -> Dict[str, List[int]]:
        if "episode_index" not in self._local_columns:
            raise KeyError(
                "Local LeRobot parquet reader requires an 'episode_index' column "
                "to build episode ranges."
            )
        episode_index = self._local_table["episode_index"].to_numpy()
        starts = []
        stops = []
        if len(episode_index) == 0:
            return {"from": starts, "to": stops}
        starts.append(0)
        for idx in range(1, len(episode_index)):
            if int(episode_index[idx]) != int(episode_index[idx - 1]):
                stops.append(idx)
                starts.append(idx)
        stops.append(len(episode_index))
        return {"from": starts, "to": stops}

    def _build_episode_tasks(self) -> List[str]:
        episodes = getattr(self.dataset.meta, "episodes", None)
        if episodes is None:
            return []
        return ["" if episode.get("task") is None else str(episode.get("task")) for episode in episodes]

    def get_column(self, name: str) -> List:
        if self._local_table is not None:
            if name not in self._local_columns:
                raise KeyError(name)
            return self._local_table[name].tolist()

        hf_dataset = self.dataset.hf_dataset
        if name not in hf_dataset.column_names:
            raise KeyError(name)
        return hf_dataset[name]

    def _local_video_path(self, video_key: str, episode_row) -> Path:
        chunk_column = f"videos/{video_key}/chunk_index"
        file_column = f"videos/{video_key}/file_index"
        required_columns = {chunk_column, file_column}
        missing = required_columns.difference(episode_row.index)
        if missing:
            raise KeyError(
                f"Episode metadata is missing video location columns for {video_key!r}: "
                f"{sorted(missing)}"
            )
        relative_path = self.info["video_path"].format(
            video_key=video_key,
            chunk_index=int(episode_row[chunk_column]),
            file_index=int(episode_row[file_column]),
        )
        video_path = self.root / relative_path
        if not video_path.is_file():
            raise FileNotFoundError(f"LeRobot video file not found: {video_path}")
        return video_path

    @staticmethod
    def _decode_video_frame(video_path: Path, timestamp_sec: float) -> np.ndarray:
        try:
            import av
        except ImportError as exc:
            raise ImportError(
                "PyAV is required to decode local LeRobot video features."
            ) from exc

        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            target_pts = max(0, int(timestamp_sec / float(stream.time_base)))
            container.seek(
                target_pts,
                stream=stream,
                any_frame=False,
                backward=True,
            )
            closest_frame = None
            closest_delta = float("inf")
            tolerance_sec = 0.5 / float(stream.average_rate)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                frame_timestamp = float(frame.pts * stream.time_base)
                delta = abs(frame_timestamp - timestamp_sec)
                if delta < closest_delta:
                    closest_frame = frame
                    closest_delta = delta
                if frame_timestamp >= timestamp_sec - tolerance_sec:
                    break

            if closest_frame is None:
                raise RuntimeError(
                    f"Could not decode a frame near t={timestamp_sec:.6f}s from {video_path}."
                )
            return closest_frame.to_ndarray(format="rgb24")

    def get_video_frame(self, video_key: str, idx: int) -> np.ndarray:
        if video_key not in self.video_keys:
            raise KeyError(f"{video_key!r} is not a video feature.")
        if self._local_table is None:
            sample = self.dataset[int(idx)]
            if video_key not in sample:
                raise KeyError(
                    f"Feature {video_key!r} missing from official LeRobot sample."
                )
            return np.asarray(sample[video_key])
        if self._local_episodes_table is None:
            raise FileNotFoundError(
                f"Local LeRobot dataset has no episode metadata under "
                f"{self.root / 'meta' / 'episodes'}."
            )
        if idx < 0 or idx >= self.length:
            raise IndexError(idx)

        episode_stops = np.asarray(self.episode_data_index["to"], dtype=np.int64)
        episode_idx = int(np.searchsorted(episode_stops, idx, side="right"))
        episode_row = self._local_episodes_table.iloc[episode_idx]
        episode_start = int(self.episode_data_index["from"][episode_idx])
        from_timestamp_column = f"videos/{video_key}/from_timestamp"
        if from_timestamp_column not in episode_row.index:
            raise KeyError(
                f"Episode metadata is missing {from_timestamp_column!r}."
            )
        timestamp_sec = (
            float(episode_row[from_timestamp_column])
            + (int(idx) - episode_start) / float(self.fps)
        )
        return self._decode_video_frame(
            self._local_video_path(video_key, episode_row),
            timestamp_sec,
        )

    def iter_video_frames(self, video_key: str):
        if self._local_table is None:
            for idx in range(self.length):
                yield self.get_video_frame(video_key, idx)
            return
        if self._local_episodes_table is None:
            raise FileNotFoundError(
                f"Local LeRobot dataset has no episode metadata under "
                f"{self.root / 'meta' / 'episodes'}."
            )
        try:
            import av
        except ImportError as exc:
            raise ImportError(
                "PyAV is required to decode local LeRobot video features."
            ) from exc

        seen_paths = set()
        for _, episode_row in self._local_episodes_table.iterrows():
            video_path = self._local_video_path(video_key, episode_row)
            if video_path in seen_paths:
                continue
            seen_paths.add(video_path)
            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                for frame in container.decode(stream):
                    yield frame.to_ndarray(format="rgb24")

    def __getitem__(self, idx: int) -> Dict[str, object]:
        if self._local_table is not None:
            return dict(self._local_table.iloc[idx])
        return self.dataset[idx]
