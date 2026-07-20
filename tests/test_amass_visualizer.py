# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path

import numpy as np
import pytest

from sparse2smpl.amass_io import write_amass_smpl
from sparse2smpl.visualize import (
    AMASSSequence,
    _camera_space,
    _fixed_bounds,
    _frame_title,
    _plot_coordinates,
    _world_coordinate_convention,
    load_amass_sequence,
    render_smpl_surface,
    select_frame_indices,
)


SMPL_ROOT = Path("models/smpl_models")


def test_loads_base_smpl_archive_and_source_frame_ids(tmp_path):
    path = tmp_path / "base.npz"
    write_amass_smpl(
        path,
        poses=np.zeros((3, 72)),
        trans=np.zeros((3, 3)),
        betas=np.arange(10, dtype=np.float64),
        gender="neutral",
        mocap_framerate=120.0,
        root_joint_offset=np.zeros(3),
        source_frame_ids=np.asarray([10, 11, 12]),
    )

    sequence = load_amass_sequence(path)

    assert sequence.poses.shape == (3, 72)
    assert sequence.source_pose_dimension == 72
    assert sequence.frame_ids.tolist() == [10, 11, 12]
    assert sequence.mocap_framerate == pytest.approx(120.0)
    assert sequence.times.tolist() == pytest.approx([0.0, 1.0 / 120.0, 2.0 / 120.0])
    assert sequence.world_up_axis == "z"
    assert sequence.world_forward_axis == "-y"


def test_nonzero_times_require_visualization_opt_in(tmp_path):
    path = tmp_path / "bundle_motion.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((3, 72), dtype=np.float32),
        trans=np.zeros((3, 3), dtype=np.float32),
        betas=np.zeros(10, dtype=np.float32),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(10.0),
        mocap_time_length=np.asarray(0.3),
        times=np.asarray([1.7, 1.8, 1.9]),
    )

    with pytest.raises(ValueError, match="times must start at zero"):
        load_amass_sequence(path)

    sequence = load_amass_sequence(path, allow_time_offset=True)

    assert sequence.times.tolist() == pytest.approx([0.0, 0.1, 0.2])


def test_base_smpl_without_axis_metadata_falls_back_to_amass_world(tmp_path):
    path = tmp_path / "legacy_base.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(30.0),
    )

    sequence = load_amass_sequence(path)

    assert sequence.world_up_axis == "z"
    assert sequence.world_forward_axis == "-y"


def test_adapts_common_156d_amass_layout_to_base_smpl(tmp_path):
    path = tmp_path / "smplh.npz"
    poses = np.zeros((2, 156), dtype=np.float64)
    poses[:, :66] = np.arange(66, dtype=np.float64)
    poses[:, 66:] = 999.0
    np.savez_compressed(
        path,
        poses=poses,
        trans=np.zeros((2, 3)),
        betas=np.arange(16, dtype=np.float64),
        gender=np.asarray(b"male"),
        mocap_frame_rate=np.asarray(60.0),
    )

    sequence = load_amass_sequence(path)

    assert sequence.poses.shape == (2, 72)
    np.testing.assert_allclose(sequence.poses[:, :66], poses[:, :66])
    np.testing.assert_array_equal(sequence.poses[:, 66:], np.zeros((2, 6)))
    np.testing.assert_array_equal(sequence.betas, np.arange(10, dtype=np.float64))
    assert sequence.gender == "male"
    assert sequence.source_pose_dimension == 156
    assert sequence.times.tolist() == pytest.approx([0.0, 1.0 / 60.0])
    assert sequence.world_up_axis == "z"
    assert sequence.world_forward_axis == "-y"


def test_explicit_z_up_metadata_overrides_base_smpl_fallback(tmp_path):
    path = tmp_path / "z_up_base.npz"
    write_amass_smpl(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=30.0,
        root_joint_offset=np.zeros(3),
        world_up_axis=np.asarray("z"),
        world_forward_axis=np.asarray("-y"),
    )

    sequence = load_amass_sequence(path)

    assert sequence.world_up_axis == "z"
    assert sequence.world_forward_axis == "-y"


@pytest.mark.parametrize(
    ("coordinate_metadata", "message"),
    (
        ({"world_up_axis": np.asarray("z")}, "provided together"),
        (
            {
                "world_up_axis": np.asarray("z"),
                "world_forward_axis": np.asarray("+y"),
            },
            "right-handed",
        ),
        (
            {
                "world_up_axis": np.asarray(["z"]),
                "world_forward_axis": np.asarray("-y"),
            },
            "scalar string",
        ),
    ),
)
def test_rejects_invalid_world_coordinate_metadata(tmp_path, coordinate_metadata, message):
    path = tmp_path / "bad_coordinates.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(30.0),
        **coordinate_metadata,
    )

    with pytest.raises(ValueError, match=message):
        load_amass_sequence(path)


def test_z_up_follow_camera_and_plot_mapping_preserve_height():
    convention = _world_coordinate_convention("z", "-y")
    joints = np.asarray(
        [
            [
                [10.0, 20.0, 3.0],
                [12.0, 17.0, 5.0],
            ]
        ]
    )
    vertices = np.asarray(
        [
            [
                [11.0, 22.0, 4.0],
                [9.0, 17.0, 6.0],
            ]
        ]
    )

    followed_vertices, followed_joints = _camera_space(
        vertices,
        joints,
        camera_mode="follow",
        convention=convention,
    )
    np.testing.assert_allclose(
        followed_joints,
        [[[0.0, 0.0, 3.0], [2.0, -3.0, 5.0]]],
    )
    np.testing.assert_allclose(
        followed_vertices,
        [[[1.0, 2.0, 4.0], [-1.0, -3.0, 6.0]]],
    )

    plotted_vertices = _plot_coordinates(followed_vertices, convention)
    plotted_joints = _plot_coordinates(followed_joints, convention)
    np.testing.assert_allclose(
        plotted_vertices,
        [[[1.0, -2.0, 4.0], [-1.0, 3.0, 6.0]]],
    )
    np.testing.assert_allclose(
        plotted_joints,
        [[[0.0, 0.0, 3.0], [2.0, 3.0, 5.0]]],
    )
    center, radius = _fixed_bounds(plotted_vertices)
    np.testing.assert_allclose(center, [0.0, 0.5, 5.0])
    assert radius == pytest.approx(2.8)
    assert convention.plot_axis_labels == ("x left", "-y forward", "z up")


def test_rejects_mocap_time_length_inconsistent_with_frame_rate(tmp_path):
    path = tmp_path / "bad_duration.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(30.0),
        mocap_time_length=np.asarray(1.0),
    )

    with pytest.raises(ValueError, match="frame_count / mocap_framerate"):
        load_amass_sequence(path)


def test_frame_title_uses_explicit_sequence_time():
    sequence = AMASSSequence(
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=30.0,
        times=np.asarray([0.0, 0.35]),
        frame_ids=np.asarray([10, 20]),
        source_pose_dimension=72,
    )

    assert _frame_title(sequence, 1) == "frame 20 · 0.35 s"


def test_blank_source_frame_ids_fall_back_to_frame_ids(tmp_path):
    path = tmp_path / "base.npz"
    write_amass_smpl(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=30.0,
        root_joint_offset=np.zeros(3),
        source_frame_ids=np.asarray(["", ""]),
        frame_ids=np.asarray(["000002", "000005"]),
    )

    sequence = load_amass_sequence(path)

    assert sequence.frame_ids.tolist() == ["000002", "000005"]


def test_rejects_unsupported_amass_pose_dimension(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((2, 69)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(30.0),
    )

    with pytest.raises(ValueError, match="unsupported pose dimension 69"):
        load_amass_sequence(path)


def test_rejects_empty_amass_sequence(tmp_path):
    path = tmp_path / "empty.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((0, 72)),
        trans=np.zeros((0, 3)),
        betas=np.zeros(10),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(30.0),
    )

    with pytest.raises(ValueError, match="contains no frames"):
        load_amass_sequence(path)


def test_frame_selection_is_half_open_and_applies_limit():
    indices = select_frame_indices(20, start=2, stop=15, stride=3, max_frames=3)
    assert indices.tolist() == [2, 5, 8]

    with pytest.raises(ValueError, match="stride must be positive"):
        select_frame_indices(20, stride=0)
    with pytest.raises(ValueError, match="stop must be"):
        select_frame_indices(20, start=4, stop=4)


@pytest.mark.skipif(not SMPL_ROOT.exists(), reason="SMPL models are not present")
def test_renders_surface_contact_sheet_from_amass_like_sequence(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("torch")
    pytest.importorskip("smplx")
    path = tmp_path / "motion.npz"
    output = tmp_path / "surface.png"
    poses = np.zeros((3, 72), dtype=np.float64)
    poses[1, 3] = 0.25
    poses[2, 6] = -0.25
    write_amass_smpl(
        path,
        poses=poses,
        trans=np.zeros((3, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=30.0,
        root_joint_offset=np.zeros(3),
    )
    sequence = load_amass_sequence(path)

    result = render_smpl_surface(
        sequence,
        np.asarray([0, 1, 2]),
        output,
        model_root=SMPL_ROOT,
        batch_size=2,
        dpi=50,
        show_joints=True,
    )

    assert result.output_kind == "preview"
    assert result.rendered_frames == 3
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output.stat().st_size > 1000
