import numpy as np

from data_converter.debug.debug_ft_alignment_lerobot_v3 import _valid_ft_summary
from diffusion_policy.dataset.hirol_lerobot_v3_dataset import (
    HirolLeRobotV3Dataset,
    _coerce_numeric_array,
)


def _make_half_open_dataset():
    dataset = HirolLeRobotV3Dataset.__new__(HirolLeRobotV3Dataset)
    dataset.use_ft = True
    dataset.episode_index = np.array([0], dtype=np.int64)
    dataset.ft_episode_ranges = [range(0, 5)]
    dataset.timestamps = np.array([1.0], dtype=np.float64)
    dataset.ft_timestamps = np.array(
        [
            1.0 - 4.0 / 120.0,
            1.0 - 3.0 / 120.0,
            1.0 - 2.0 / 120.0,
            1.0 - 1.0 / 120.0,
            1.0,
        ],
        dtype=np.float64,
    )
    dataset.ft_data = np.repeat(
        dataset.ft_timestamps[:, None],
        repeats=6,
        axis=1,
    ).astype(np.float32)
    dataset.ft_window_sec = 1.0 / 30.0
    dataset.ft_steps = 4
    dataset.ft_dim = 6
    return dataset


def test_sample_ft_window_uses_half_open_target_grid():
    dataset = _make_half_open_dataset()

    aligned, mask = dataset._sample_ft_window(0)

    expected_timestamps = 1.0 - np.arange(4, 0, -1, dtype=np.float64) / 120.0
    np.testing.assert_allclose(aligned[:, 0], expected_timestamps, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(mask, np.ones(4, dtype=np.bool_))
    assert not np.any(np.isclose(aligned[:, 0], 1.0))


def test_debug_summary_matches_half_open_dataloader_protocol():
    dataset = _make_half_open_dataset()

    summary = _valid_ft_summary(dataset, 0)

    assert summary["raw_count"] == 4
    assert summary["raw_in_half_open_window"]
    assert summary["target_grid_is_half_open"]
    assert summary["target_step_matches"]
    assert summary["invalid_slots_are_zero"]
    np.testing.assert_allclose(summary["target_step_sec"], 1.0 / 120.0)
    np.testing.assert_allclose(summary["raw_max"], 1.0 - 1.0 / 120.0)


def test_sample_ft_window_tolerates_float32_timestamp_quantization():
    dataset = _make_half_open_dataset()
    dataset.timestamps = np.array([2.933333396911621], dtype=np.float64)
    dataset.ft_timestamps = np.array(
        [
            2.9000000953674316,
            2.9083333015441895,
            2.9166667461395264,
            2.924999952316284,
            2.933333396911621,
        ],
        dtype=np.float64,
    )
    dataset.ft_data = np.repeat(
        dataset.ft_timestamps[:, None],
        repeats=6,
        axis=1,
    ).astype(np.float32)

    aligned, mask = dataset._sample_ft_window(0)

    np.testing.assert_array_equal(mask, np.ones(4, dtype=np.bool_))
    np.testing.assert_allclose(
        aligned[:, 0],
        dataset.ft_timestamps[:4],
        rtol=0,
        atol=1e-6,
    )


def test_coerce_numeric_array_stacks_nested_object_pose():
    pose = np.eye(4, dtype=np.float32)
    nested_pose = np.empty((4,), dtype=object)
    for row_idx in range(4):
        nested_pose[row_idx] = pose[row_idx]

    result = _coerce_numeric_array(nested_pose, dtype=np.float64)

    assert result.shape == (4, 4)
    np.testing.assert_allclose(result, pose)


def test_homogeneous_pose_transform_outputs_position_and_quaternion_xyzw():
    dataset = HirolLeRobotV3Dataset.__new__(HirolLeRobotV3Dataset)
    dataset.episode_ranges = [range(0, 2)]
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], repeats=2, axis=0)
    poses[0, :3, 3] = [0.1, 0.2, 0.3]
    poses[1, :3, :3] = [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    result = dataset._transform_feature_array(
        poses,
        transform="homogeneous_pose_to_pos_quat_xyzw",
        field_name="pose",
    )

    assert result.shape == (2, 7)
    np.testing.assert_allclose(result[0], [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(
        result[1, 3:],
        [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)],
        atol=1e-7,
    )
