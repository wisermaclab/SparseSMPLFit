# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path

import numpy as np
import pytest

from sparse2smpl.avi_compare import (
    PerspectiveCamera,
    VideoInfo,
    _as_y_up_coordinates,
    _fit_camera_to_viewport,
    _inplace_geometry,
    _world_reference_camera,
    discover_profile_reference_camera,
    discover_source_avi,
    synchronize_frames,
)
from sparse2smpl.visualize import AMASSSequence


def _sequence(frame_count=1748, fps=120.0):
    return AMASSSequence(
        poses=np.zeros((frame_count, 72), dtype=np.float64),
        trans=np.zeros((frame_count, 3), dtype=np.float64),
        betas=np.zeros(10, dtype=np.float64),
        gender="neutral",
        mocap_framerate=fps,
        times=np.arange(frame_count, dtype=np.float64) / fps,
        frame_ids=np.arange(1, frame_count + 1, dtype=np.int64),
        source_pose_dimension=72,
    )


def test_z_up_coordinates_normalize_to_visualizer_y_up_world():
    points = np.asarray([[1.0, -3.0, 2.0]])

    normalized = _as_y_up_coordinates(
        points,
        world_up_axis="z",
        world_forward_axis="-y",
    )

    np.testing.assert_allclose(normalized, [[1.0, 2.0, 3.0]])


def test_timestamp_sync_trims_motion_to_the_video_tail():
    sequence = _sequence()
    video = VideoInfo(Path("trial.avi"), fps=30.0, frame_count=435, width=320, height=240)

    synced = synchronize_frames(sequence, target_fps=30.0, video_info=video)

    np.testing.assert_array_equal(synced.video_indices, np.arange(435))
    np.testing.assert_array_equal(synced.motion_indices, np.arange(0, 1737, 4))
    assert synced.timestamps[-1] == pytest.approx(434 / 30.0)
    assert synced.maximum_sync_error == pytest.approx(0.0)


def test_timestamp_sync_rejects_upsampling_the_slowest_source():
    video = VideoInfo(Path("trial.avi"), fps=30.0, frame_count=3, width=320, height=240)

    with pytest.raises(ValueError, match="slowest source rate"):
        synchronize_frames(_sequence(frame_count=12), target_fps=60.0, video_info=video)


def test_timestamp_sync_auto_uses_the_slowest_source_rate():
    sequence = _sequence(frame_count=12, fps=10.0)
    video = VideoInfo(Path("trial.avi"), fps=30.0, frame_count=34, width=320, height=240)

    synced = synchronize_frames(sequence, target_fps=None, video_info=video)

    assert synced.playback_fps == pytest.approx(10.0)
    np.testing.assert_array_equal(synced.motion_indices, np.arange(12))
    np.testing.assert_array_equal(synced.video_indices, np.arange(0, 34, 3))


def test_timestamp_sync_auto_uses_motion_rate_without_video():
    synced = synchronize_frames(_sequence(frame_count=12, fps=10.0))

    assert synced.playback_fps == pytest.approx(10.0)
    np.testing.assert_array_equal(synced.motion_indices, np.arange(12))


def test_timestamp_sync_offsets_a_segment_into_its_source_video():
    sequence = _sequence(frame_count=4, fps=10.0)
    video = VideoInfo(Path("trial.avi"), fps=30.0, frame_count=300, width=320, height=240)

    synced = synchronize_frames(
        sequence,
        video_info=video,
        video_time_offset_seconds=2.0,
    )

    np.testing.assert_array_equal(synced.motion_indices, np.arange(4))
    np.testing.assert_array_equal(synced.video_indices, [60, 63, 66, 69])
    assert synced.maximum_sync_error == pytest.approx(0.0)


def test_timestamp_sync_rejects_video_offset_without_video():
    with pytest.raises(ValueError, match="requires video_info"):
        synchronize_frames(_sequence(frame_count=4), video_time_offset_seconds=1.0)


def test_perspective_camera_projects_its_target_to_the_principal_point():
    camera = PerspectiveCamera(
        position=np.array([1.9, 1.2, 4.0]),
        target=np.zeros(3),
        world_up=np.array([0.0, 1.0, 0.0]),
        focal_px=276.0,
        principal_px=(159.5, 119.5),
    )

    pixels, depth = camera.project(np.zeros((1, 3)), width=320, height=240)

    np.testing.assert_allclose(pixels[0], [159.5, 119.5])
    assert depth[0] > 0.0


def test_static_camera_fit_keeps_the_complete_trajectory_inside_the_margin():
    camera = PerspectiveCamera(
        position=np.array([0.0, 0.0, 5.0]),
        target=np.zeros(3),
        world_up=np.array([0.0, 1.0, 0.0]),
        focal_px=140.0,
        reference_size=(320, 240),
    )
    vertices = np.asarray(
        [
            [[-0.5, -1.0, 0.0], [0.5, 1.0, 0.0]],
            [[2.5, -1.0, 0.0], [3.5, 1.0, 0.0]],
        ]
    )

    fitted = _fit_camera_to_viewport(
        camera,
        vertices,
        width=320,
        height=240,
        margin_px=16.0,
    )
    pixels, depth = fitted.project(vertices.reshape(-1, 3), width=320, height=240)

    assert np.all(depth > 0.0)
    assert float(np.min(pixels[:, 0])) >= 16.0 - 1e-8
    assert float(np.max(pixels[:, 0])) <= 303.0 + 1e-8
    assert float(np.min(pixels[:, 1])) >= 16.0 - 1e-8
    assert float(np.max(pixels[:, 1])) <= 223.0 + 1e-8
    np.testing.assert_allclose(fitted.position, camera.position)
    np.testing.assert_allclose(fitted.target, camera.target)
    np.testing.assert_allclose(fitted.world_up, camera.world_up)


def test_world_reference_camera_looks_forward_and_frames_complete_motion():
    vertices = np.asarray(
        [
            [[[-0.5, 0.0, 2.0], [0.5, 1.8, 2.4]]],
            [[[1.5, 0.0, 3.0], [2.5, 1.8, 3.4]]],
        ]
    ).reshape(2, 2, 3)

    camera = _world_reference_camera(vertices, width=320, height=240)
    fitted = _fit_camera_to_viewport(
        camera,
        vertices,
        320,
        240,
        margin_px=16.0,
    )
    pixels, depth = fitted.project(vertices.reshape(-1, 3), width=320, height=240)

    np.testing.assert_allclose(
        (camera.target - camera.position) / np.linalg.norm(camera.target - camera.position),
        [0.0, 0.0, 1.0],
    )
    assert np.all(depth > 0.0)
    assert float(np.min(pixels[:, 0])) >= 16.0 - 1e-8
    assert float(np.max(pixels[:, 0])) <= 303.0 + 1e-8
    assert float(np.min(pixels[:, 1])) >= 16.0 - 1e-8
    assert float(np.max(pixels[:, 1])) <= 223.0 + 1e-8


def test_inplace_geometry_removes_only_horizontal_root_travel():
    joints = np.zeros((2, 24, 3), dtype=np.float64)
    joints[:, 0] = [[1.0, 0.9, 3.0], [4.0, 1.1, -2.0]]
    joints[:, 1] = joints[:, 0] + [0.2, 0.4, -0.3]
    vertices = np.stack(
        (
            joints[:, 0] + [0.1, -0.8, 0.2],
            joints[:, 0] + [-0.2, 0.7, -0.1],
        ),
        axis=1,
    )

    inplace_vertices, inplace_joints = _inplace_geometry(vertices, joints)

    np.testing.assert_allclose(inplace_joints[:, 0, [0, 2]], 0.0)
    np.testing.assert_allclose(inplace_joints[:, :, 1], joints[:, :, 1])
    np.testing.assert_allclose(inplace_vertices[:, :, 1], vertices[:, :, 1])
    np.testing.assert_allclose(
        inplace_joints[:, 1] - inplace_joints[:, 0],
        joints[:, 1] - joints[:, 0],
    )


def test_profile_reference_camera_is_discovered_from_cmu_archive_metadata(tmp_path):
    motion = tmp_path / "motion.npz"
    np.savez(
        motion,
        retarget_profile=np.asarray("cmu_asf_amc_base_smpl"),
    )

    camera, profile_path = discover_profile_reference_camera(motion)

    assert profile_path is not None
    assert profile_path.name == "cmu.yaml"
    assert camera is not None
    np.testing.assert_allclose(camera.position, [2.11, 1.33, 4.44])
    np.testing.assert_allclose(camera.target, 0.0)
    np.testing.assert_allclose(camera.world_up, [0.0, 1.0, 0.0])
    assert camera.focal_px == pytest.approx(264.0)
    assert camera.reference_size == (320, 240)


def test_explicit_profile_without_reference_camera_uses_automatic_fallback(tmp_path):
    motion = tmp_path / "motion.npz"
    np.savez(motion, profile=np.asarray("rtpose"))

    camera, profile_path = discover_profile_reference_camera(
        motion,
        explicit_profile="rtpose",
    )

    assert camera is None
    assert profile_path is not None
    assert profile_path.name == "rtpose.yaml"


def test_avi_discovery_uses_provenance_but_stays_inside_data(tmp_path):
    data_root = tmp_path / "data"
    trial_dir = data_root / "dataset" / "walk"
    trial_dir.mkdir(parents=True)
    avi = trial_dir / "trial_01.avi"
    avi.touch()
    motion = tmp_path / "motion.npz"
    np.savez(
        motion,
        source_motion=np.asarray("data/dataset/walk/trial_01.amc.txt"),
        source_sequence=np.asarray("trial_01"),
    )

    discovered = discover_source_avi(motion, data_root)

    assert discovered == avi.resolve()


def test_avi_discovery_does_not_follow_provenance_outside_data(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    outside = tmp_path / "outside.avi"
    outside.touch()
    motion = tmp_path / "motion.npz"
    np.savez(motion, source_avi=np.asarray(str(outside)))

    assert discover_source_avi(motion, data_root) is None
