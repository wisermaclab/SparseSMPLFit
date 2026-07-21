# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sparse2smpl.amass_io import (
    convert_base_smpl_to_amass_world,
    validate_amass_smpl,
    write_amass_smpl,
)
from sparse2smpl.cmu.amc import parse_amc
from sparse2smpl.cmu.asf import parse_asf
from sparse2smpl.cmu.c3d import (
    read_c3d_metadata,
    read_c3d_trajectories,
    validate_c3d_sync,
)
from sparse2smpl.cmu.cli import _frame_rate
from sparse2smpl.cmu.profile import load_cmu_profile
from sparse2smpl.cmu.retarget import (
    _rotation_between_vectors,
    _root_positions,
    _smpl_rest_skeleton,
    _source_global_rotations,
    _source_local_rotations,
    _source_posed_endpoints,
    retarget_to_smpl,
)
from sparse2smpl.smpl_surface import generate_smpl_surface
from sparse2smpl.cmu.rotations import (
    axis_angle_to_matrix,
    axis_rotation,
    compose_euler,
    matrix_to_axis_angle,
    unwrap_axis_angle_sequence,
)
from sparse2smpl.cmu.shape import fit_shape_from_asf, refine_shape_from_c3d


SAMPLE_DIR = Path("data/CMU/walking straight")
SAMPLE_ASF = SAMPLE_DIR / "105.asf"
SAMPLE_AMC = SAMPLE_DIR / "105_02.amc.txt"
SAMPLE_C3D = SAMPLE_DIR / "105_02.c3d"
SMPL_ROOT = Path("models/smpl_models")


@pytest.fixture
def tiny_profile(tmp_path):
    path = tmp_path / "cmu.yaml"
    path.write_text(
        """\
version: 1
name: tiny
source:
  dataset: synthetic
  pipeline: acclaim_asf_amc
  skeleton_format: asf
  motion_format: amc
  sync_metadata_format: c3d
pose_analysis:
  enabled: false
  side_swap_detection: false
coordinate_transform:
  axes: [0, 1, 2]
  signs: [1, 1, 1]
length_scale: cmu_inches
frame_rate: 60
joint_mappings:
  - {smpl: pelvis, sources: [root]}
  - {smpl: left_hip, sources: [hip]}
shape_limb_edges:
  - {name: hip, smpl: [pelvis, left_hip], source_bones: [hip]}
"""
    )
    return load_cmu_profile(path)


@pytest.fixture
def tiny_asf(tmp_path, tiny_profile):
    path = tmp_path / "tiny.asf"
    path.write_text(
        """\
:version 1.10
:name tiny
:units
 length 0.5
 angle deg
:root
 order TX TY TZ RX RY RZ
 axis XYZ
 position 0 0 0
 orientation 0 0 0
:bonedata
 begin
  id 1
  name hip
  direction 1 0 0
  length 2
  axis 0 0 90 XYZ
  dof rx
  limits (-90 90)
 end
:hierarchy
 begin
  root hip
 end
"""
    )
    return parse_asf(path, tiny_profile)


def test_asf_parser_normalizes_cmu_lengths_and_angles(tiny_asf):
    assert tiny_asf.length_scale_to_m == pytest.approx(0.0254 / 0.5)
    assert tiny_asf.bones[0].length == pytest.approx(2.0 * 0.0254 / 0.5)
    np.testing.assert_allclose(tiny_asf.bones[0].axis, [0.0, 0.0, np.pi / 2.0])
    assert tiny_asf.parents == {"hip": "root"}


def test_amc_parser_uses_asf_channel_order_and_internal_units(tmp_path, tiny_asf):
    path = tmp_path / "tiny.amc"
    path.write_text(
        """\
:FULLY-SPECIFIED
:DEGREES
1
root 1 2 3 10 20 30
hip 45
2
root 2 3 4 11 21 31
hip 46
"""
    )
    motion = parse_amc(path, tiny_asf)

    assert motion.frame_ids.tolist() == [1, 2]
    np.testing.assert_allclose(motion.channels["root"][0, :3], np.asarray([1, 2, 3]) * 0.0508)
    assert motion.channels["root"][0, 3] == pytest.approx(np.radians(10.0))
    assert motion.channels["hip"][0, 0] == pytest.approx(np.pi / 4.0)


def test_asf_axis_correction_is_transposed_from_row_to_column_convention(tmp_path, tiny_asf):
    path = tmp_path / "axis.amc"
    path.write_text(
        """\
:FULLY-SPECIFIED
:DEGREES
1
root 0 0 0 0 0 0
hip 45
"""
    )
    motion = parse_amc(path, tiny_asf)

    # The ASF bone frame is Rz(90 degrees), so its local +x rotation axis is
    # global +y. Acclaim documents row-vector Cinv*M*C; with active column
    # vectors this is C*M*C.T, which must therefore equal Ry(45 degrees).
    actual = _source_local_rotations(tiny_asf, motion)["hip"][0]
    expected = axis_rotation("y", np.pi / 4.0)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_amc_parser_rejects_missing_fully_specified_joint(tmp_path, tiny_asf):
    path = tmp_path / "bad.amc"
    path.write_text(":FULLY-SPECIFIED\n:DEGREES\n1\nroot 0 0 0 0 0 0\n")
    with pytest.raises(ValueError, match="missing fully-specified joints"):
        parse_amc(path, tiny_asf)


def test_amc_parser_rejects_gapped_frame_ids(tmp_path, tiny_asf):
    path = tmp_path / "gapped.amc"
    path.write_text(
        ":FULLY-SPECIFIED\n:DEGREES\n"
        "1\nroot 0 0 0 0 0 0\nhip 0\n"
        "3\nroot 0 0 0 0 0 0\nhip 0\n"
    )

    with pytest.raises(ValueError, match="must be contiguous"):
        parse_amc(path, tiny_asf)


def test_fixed_axis_euler_order_matches_active_column_convention():
    angles = [0.3, -0.4, 0.2]
    expected = axis_rotation("z", angles[2]) @ axis_rotation("y", angles[1]) @ axis_rotation("x", angles[0])
    np.testing.assert_allclose(compose_euler(angles, "XYZ"), expected, atol=1e-12)


def test_minimum_rest_alignment_maps_source_direction_without_reflection():
    source = np.asarray([0.3, -0.9, 0.2])
    target = np.asarray([-0.2, -0.8, 0.5])
    rotation = _rotation_between_vectors(source, target)

    np.testing.assert_allclose(
        rotation @ (source / np.linalg.norm(source)),
        target / np.linalg.norm(target),
        atol=1e-12,
    )
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_reviewed_cmu_profile_fixes_base_smpl_distal_joints_and_scales_legs():
    profile = load_cmu_profile("profiles/cmu.yaml")

    assert profile.source_dataset == "CMU"
    assert profile.source_pipeline == "acclaim_asf_amc"
    assert profile.pose_analysis.enabled is False
    assert profile.pose_analysis.side_swap_detection is False
    assert profile.visualization_reference_camera is not None
    assert profile.visualization_reference_camera.calibrated is False
    assert profile.visualization_reference_camera.frame == "model_world"
    assert profile.visualization_reference_camera.position == (2.11, 1.33, 4.44)
    assert profile.visualization_reference_camera.focal_px == pytest.approx(264.0)
    assert profile.visualization_reference_camera.reference_size == (320, 240)
    assert profile.coordinate_transform.axes == (0, 1, 2)
    assert profile.coordinate_transform.signs == (1.0, 1.0, 1.0)
    np.testing.assert_allclose(profile.source_to_smpl, np.eye(3))
    assert profile.fixed_smpl_joints == (
        "left_wrist",
        "right_wrist",
        "left_hand",
        "right_hand",
    )
    assert profile.mapping_by_smpl["spine3"].rest_child == "neck"
    assert len(profile.lateral_motion_scales) == 1
    assert profile.lateral_motion_scales[0].mode == "preserve_bilateral_spans"
    assert profile.lateral_motion_scales[0].smpl_joints == (
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    )


def test_source_frame_rate_is_profile_owned_and_sync_metadata_only_confirms_it():
    assert _frame_rate(120.0, None) == pytest.approx(120.0)
    assert _frame_rate(120.0, SimpleNamespace(point_rate=120.0)) == pytest.approx(120.0)

    with pytest.raises(ValueError, match="profile frame_rate.*conflicts"):
        _frame_rate(120.0, SimpleNamespace(point_rate=100.0))


def test_direct_retarget_pipeline_is_selected_and_validated_from_yaml(tmp_path):
    profile_text = Path("profiles/cmu.yaml").read_text()
    unsupported = tmp_path / "unsupported.yaml"
    unsupported.write_text(
        profile_text.replace(
            "pipeline: acclaim_asf_amc",
            "pipeline: another_pipeline",
            1,
        )
    )

    with pytest.raises(ValueError, match="unsupported source.pipeline"):
        load_cmu_profile(unsupported)

    reflecting = tmp_path / "reflecting.yaml"
    reflecting.write_text(
        profile_text.replace("signs: [1, 1, 1]", "signs: [-1, 1, 1]", 1)
    )
    with pytest.raises(ValueError, match=r"proper rotation.*determinant \+1"):
        load_cmu_profile(reflecting)


def test_source_to_smpl_rotation_is_declared_by_coordinate_transform(tmp_path):
    profile_text = Path("profiles/cmu.yaml").read_text()
    alternate = tmp_path / "alternate-transform.yaml"
    alternate.write_text(
        profile_text.replace(
            "  axes: [0, 1, 2]\n  signs: [1, 1, 1]",
            "  axes: [0, 2, 1]\n  signs: [1, 1, -1]",
            1,
        )
    )

    profile = load_cmu_profile(alternate)
    expected_source_to_smpl = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ]
    )
    np.testing.assert_allclose(profile.source_to_smpl, expected_source_to_smpl)
    np.testing.assert_allclose(profile.model_to_source, expected_source_to_smpl.T)


def test_axis_angle_unwrap_preserves_rotations_and_removes_branch_jump():
    principal = np.asarray([[0.0, 0.0, 3.13], [0.0, 0.0, -3.13]])
    unwrapped = unwrap_axis_angle_sequence(principal)

    np.testing.assert_allclose(axis_angle_to_matrix(unwrapped), axis_angle_to_matrix(principal), atol=1e-10)
    assert np.linalg.norm(unwrapped[1] - unwrapped[0]) < 0.05


@pytest.mark.skipif(
    not (SAMPLE_ASF.exists() and SAMPLE_AMC.exists()),
    reason="CMU sample ASF/AMC files are not present",
)
def test_sample_knee_hinge_axes_are_anatomically_perpendicular():
    profile = load_cmu_profile("profiles/cmu.yaml")
    skeleton = parse_asf(SAMPLE_ASF, profile)
    motion = parse_amc(SAMPLE_AMC, skeleton)
    source_rotations = _source_local_rotations(skeleton, motion)

    for bone_name in ("ltibia", "rtibia"):
        rotation_vector = matrix_to_axis_angle(source_rotations[bone_name][0])
        rotation_axis = rotation_vector / np.linalg.norm(rotation_vector)
        bone_direction = skeleton.bone_by_name[bone_name].direction
        assert abs(float(np.dot(rotation_axis, bone_direction))) < 1e-6


def test_amass_base_smpl_writer_is_pickle_free_and_validated(tmp_path):
    path = tmp_path / "motion.npz"
    input_trans = np.asarray([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    root_joint_offset = np.asarray([0.1, 0.2, 0.3])
    write_amass_smpl(
        path,
        poses=np.zeros((2, 72)),
        trans=input_trans,
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=120.0,
        root_joint_offset=root_joint_offset,
        source_frame_ids=np.asarray([1, 2]),
        coordinate_transform=np.eye(3),
    )

    summary = validate_amass_smpl(path)
    assert summary["frames"] == 2
    assert summary["duration_seconds"] == pytest.approx(2.0 / 120.0)
    with np.load(path, allow_pickle=False) as data:
        assert all(not data[name].dtype.hasobject for name in data.files)
        assert data["times"].tolist() == pytest.approx([0.0, 1.0 / 120.0])
        assert float(data["mocap_time_length"]) == pytest.approx(2.0 / 120.0)
        assert data["world_up_axis"].item() == "z"
        assert data["world_forward_axis"].item() == "-y"
        expected_world_rotation = axis_rotation("x", np.pi / 2.0)
        np.testing.assert_allclose(
            axis_angle_to_matrix(data["poses"][:, :3]),
            np.repeat(expected_world_rotation[None], 2, axis=0),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            data["trans"],
            np.asarray([[1.0, -3.5, 1.9], [-1.0, 2.5, -2.1]]),
        )
    with pytest.raises(ValueError, match=r"shape \(T, 72\)"):
        write_amass_smpl(
            tmp_path / "bad.npz",
            poses=np.zeros((2, 156)),
            trans=np.zeros((2, 3)),
            betas=np.zeros(10),
            gender="neutral",
            mocap_framerate=120.0,
        )
    with pytest.raises(ValueError, match="consistent with mocap_framerate"):
        write_amass_smpl(
            tmp_path / "bad_times.npz",
            poses=np.zeros((2, 72)),
            trans=np.zeros((2, 3)),
            betas=np.zeros(10),
            gender="neutral",
            mocap_framerate=120.0,
            times=np.asarray([0.0, 1.0]),
            root_joint_offset=np.zeros(3),
        )


def test_amass_validator_rejects_incorrect_time_length(tmp_path):
    path = tmp_path / "bad_duration.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(30.0),
        times=np.asarray([0.0, 1.0 / 30.0]),
        mocap_time_length=np.asarray(2.0),
        world_up_axis=np.asarray("z"),
        world_forward_axis=np.asarray("-y"),
    )

    with pytest.raises(ValueError, match="frame_count / mocap_framerate"):
        validate_amass_smpl(path)


def test_amass_validator_rejects_incomplete_source_timing(tmp_path):
    path = tmp_path / "partial_source_timing.npz"
    write_amass_smpl(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=10.0,
        world_up_axis="z",
        world_forward_axis="-y",
    )
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: np.asarray(archive[name]) for name in archive.files}
    payload["source_capture_times"] = np.asarray([4.2, 4.3])
    np.savez_compressed(path, **payload)

    with pytest.raises(ValueError, match="source timing extension is incomplete"):
        validate_amass_smpl(path)


def test_amass_validator_rejects_mismatched_source_timing_start(tmp_path):
    path = tmp_path / "mismatched_source_timing.npz"
    write_amass_smpl(
        path,
        poses=np.zeros((2, 72)),
        trans=np.zeros((2, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=10.0,
        world_up_axis="z",
        world_forward_axis="-y",
        source_capture_times=np.asarray([4.2, 4.3]),
        source_dataset_indices=np.asarray([42, 43], dtype=np.int64),
        source_start_time_seconds=np.asarray(4.2, dtype=np.float64),
        source_start_dataset_index=np.asarray(42, dtype=np.int64),
        source_start_frame_id=np.asarray("000126"),
    )
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: np.asarray(archive[name]) for name in archive.files}
    payload["source_start_time_seconds"] = np.asarray(0.0, dtype=np.float64)
    np.savez_compressed(path, **payload)

    with pytest.raises(ValueError, match=r"source_capture_times\[0\]"):
        validate_amass_smpl(path)


def test_y_up_conversion_requires_the_shaped_smpl_root_offset():
    with pytest.raises(ValueError, match="root_joint_offset is required"):
        convert_base_smpl_to_amass_world(
            np.zeros((1, 72)),
            np.zeros((1, 3)),
            world_up_axis="y",
            world_forward_axis="z",
        )


@pytest.mark.skipif(not SMPL_ROOT.exists(), reason="SMPL models are not present")
def test_amass_world_conversion_preserves_the_generated_smpl_surface():
    poses = np.zeros((1, 72), dtype=np.float64)
    poses[0, :3] = np.asarray([0.2, -0.1, 0.3])
    trans = np.asarray([[0.3, 1.2, -0.7]], dtype=np.float64)
    betas = np.linspace(-0.3, 0.3, 10, dtype=np.float64)
    rest_joints, _ = _smpl_rest_skeleton(
        betas,
        gender="neutral",
        model_root=SMPL_ROOT,
        device="cpu",
    )
    converted_poses, converted_trans, world_rotation = (
        convert_base_smpl_to_amass_world(
            poses,
            trans,
            world_up_axis="y",
            world_forward_axis="z",
            root_joint_offset=rest_joints[0],
        )
    )

    original = generate_smpl_surface(
        poses,
        trans,
        betas,
        "neutral",
        np.asarray([0]),
        model_root=SMPL_ROOT,
    )
    converted = generate_smpl_surface(
        converted_poses,
        converted_trans,
        betas,
        "neutral",
        np.asarray([0]),
        model_root=SMPL_ROOT,
    )
    expected_vertices = np.einsum("ij,tvj->tvi", world_rotation, original.vertices)
    expected_joints = np.einsum("ij,tkj->tki", world_rotation, original.joints)
    np.testing.assert_allclose(converted.vertices, expected_vertices, atol=2e-6)
    np.testing.assert_allclose(converted.joints, expected_joints, atol=2e-6)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("poses", np.zeros((2, 72), dtype=np.float32), "float64 dtype"),
        ("betas", np.zeros((1, 10), dtype=np.float64), r"shape \(10,\)"),
        ("mocap_framerate", np.asarray(30, dtype=np.int64), "float64 dtype"),
    ],
)
def test_amass_validator_checks_stored_dtype_and_shape(tmp_path, field, value, message):
    path = tmp_path / f"bad_{field}.npz"
    payload = {
        "poses": np.zeros((2, 72), dtype=np.float64),
        "trans": np.zeros((2, 3), dtype=np.float64),
        "betas": np.zeros(10, dtype=np.float64),
        "gender": np.asarray("neutral"),
        "mocap_framerate": np.asarray(30.0, dtype=np.float64),
        "times": np.asarray([0.0, 1.0 / 30.0], dtype=np.float64),
        "mocap_time_length": np.asarray(2.0 / 30.0, dtype=np.float64),
        "world_up_axis": np.asarray("z"),
        "world_forward_axis": np.asarray("-y"),
    }
    payload[field] = value
    np.savez_compressed(path, **payload)

    with pytest.raises(ValueError, match=message):
        validate_amass_smpl(path)


def test_amass_validator_rejects_noncanonical_converted_world(tmp_path):
    path = tmp_path / "y_up_output.npz"
    np.savez_compressed(
        path,
        poses=np.zeros((1, 72), dtype=np.float64),
        trans=np.zeros((1, 3), dtype=np.float64),
        betas=np.zeros(10, dtype=np.float64),
        gender=np.asarray("neutral"),
        mocap_framerate=np.asarray(30.0, dtype=np.float64),
        times=np.asarray([0.0], dtype=np.float64),
        mocap_time_length=np.asarray(1.0 / 30.0, dtype=np.float64),
        world_up_axis=np.asarray("y"),
        world_forward_axis=np.asarray("z"),
    )

    with pytest.raises(ValueError, match="must use world_up_axis='z'"):
        validate_amass_smpl(path)


def test_amass_one_frame_clip_has_one_sampling_interval_duration(tmp_path):
    path = tmp_path / "single.npz"
    write_amass_smpl(
        path,
        poses=np.zeros((1, 72)),
        trans=np.zeros((1, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=50.0,
        world_up_axis="z",
        world_forward_axis="-y",
    )

    summary = validate_amass_smpl(path)
    assert summary["last_timestamp_seconds"] == 0.0
    assert summary["duration_seconds"] == pytest.approx(1.0 / 50.0)


@pytest.mark.skipif(not SAMPLE_C3D.exists(), reason="CMU sample C3D is not present")
def test_c3d_header_matches_sample_amc():
    profile = load_cmu_profile("profiles/cmu.yaml")
    skeleton = parse_asf(SAMPLE_ASF, profile)
    motion = parse_amc(SAMPLE_AMC, skeleton)
    metadata = read_c3d_metadata(SAMPLE_C3D)

    assert metadata.frame_count == 1748
    assert metadata.point_count == 41
    assert metadata.point_rate == pytest.approx(120.0)
    validate_c3d_sync(metadata, motion.frame_ids)


@pytest.mark.skipif(not SAMPLE_C3D.exists(), reason="CMU sample C3D is not present")
def test_c3d_reader_normalizes_labels_units_and_trajectories():
    trajectories = read_c3d_trajectories(SAMPLE_C3D)

    assert trajectories.source_units == "mm"
    assert trajectories.points.shape == (1748, 41, 3)
    assert trajectories.valid.shape == (1748, 41)
    assert trajectories.labels[0] == "Female1:LFWT"
    assert trajectories.marker_names[0] == "LFWT"
    np.testing.assert_allclose(
        trajectories.points[0, 0],
        [2.289552, 0.32611523, 0.89624554],
        atol=1e-7,
    )


@pytest.mark.skipif(
    not (SAMPLE_ASF.exists() and SAMPLE_AMC.exists() and SAMPLE_C3D.exists() and SMPL_ROOT.exists()),
    reason="CMU sample or SMPL models are not present",
)
def test_c3d_surface_refinement_accepts_inline_reviewed_layout():
    profile = load_cmu_profile("profiles/cmu.yaml")
    trajectories = read_c3d_trajectories(SAMPLE_C3D)
    # Arbitrary in-range vertices exercise the generic inline-layout path. The
    # production profile deliberately loads reviewed attachments externally.
    settings = replace(
        profile.marker_shape_refinement,
        layout_provider=None,
        marker_vertices=tuple(
            (name, index)
            for index, name in enumerate(trajectories.marker_names[:12])
        ),
        iterations=3,
        max_frames=1,
        min_markers=12,
        beta_anchor_weight=1e6,
    )
    profile = replace(profile, marker_shape_refinement=settings)
    skeleton = parse_asf(SAMPLE_ASF, profile)
    motion = parse_amc(SAMPLE_AMC, skeleton)
    initial = fit_shape_from_asf(
        skeleton,
        profile,
        gender="neutral",
        model_root=SMPL_ROOT,
        iterations=1,
        device="cpu",
    )

    refined = refine_shape_from_c3d(
        skeleton,
        motion,
        profile,
        trajectories,
        initial,
        model_root=SMPL_ROOT,
        device="cpu",
    )

    assert refined.fit_metrics["marker_refinement_status"] == "applied"
    assert refined.fit_metrics["shape_method"] == "asf_lengths+c3d_surface_markers"
    assert np.all(np.isfinite(refined.betas))
    np.testing.assert_allclose(refined.betas, initial.betas, atol=1e-7)


@pytest.mark.skipif(
    not (SAMPLE_ASF.exists() and SAMPLE_AMC.exists() and SMPL_ROOT.exists()),
    reason="CMU sample or SMPL models are not present",
)
def test_sample_direct_retarget_is_finite_continuous_and_matrix_exact():
    profile = load_cmu_profile("profiles/cmu.yaml")
    skeleton = parse_asf(SAMPLE_ASF, profile)
    motion = parse_amc(SAMPLE_AMC, skeleton)
    result = retarget_to_smpl(
        skeleton,
        motion,
        profile,
        betas=np.zeros(10),
        gender="neutral",
        model_root=SMPL_ROOT,
    )

    assert result.poses.shape == (1748, 72)
    assert result.trans.shape == (1748, 3)
    assert np.all(np.isfinite(result.poses))
    reconstructed = axis_angle_to_matrix(result.poses.reshape(-1, 24, 3))
    np.testing.assert_allclose(reconstructed, result.local_rotations, atol=1e-8)
    root_relative = np.swapaxes(reconstructed[:-1, 0], -1, -2) @ reconstructed[1:, 0]
    root_steps = np.linalg.norm(matrix_to_axis_angle(root_relative), axis=1)
    assert float(np.max(root_steps)) < 0.1

    identity = np.eye(3)
    for joint_index in (20, 21, 22, 23):
        np.testing.assert_allclose(
            result.local_rotations[:, joint_index],
            np.broadcast_to(identity, result.local_rotations[:, joint_index].shape),
            atol=1e-12,
        )
    assert np.std(np.linalg.norm(result.poses.reshape(-1, 24, 3)[:, 18], axis=1)) > 1e-3

    rest_joints, parents = _smpl_rest_skeleton(
        np.zeros(10),
        gender="neutral",
        model_root=SMPL_ROOT,
        device="cpu",
    )
    expected_root_positions = _root_positions(
        skeleton,
        motion,
        profile.source_to_smpl,
    )
    np.testing.assert_allclose(
        result.trans + rest_joints[0],
        expected_root_positions,
        atol=1e-7,
    )
    surface = generate_smpl_surface(
        result.poses,
        result.trans,
        np.zeros(10),
        "neutral",
        np.asarray([0]),
        model_root=SMPL_ROOT,
    )
    first_vertices = surface.vertices[0]
    spans = np.ptp(first_vertices, axis=0)
    assert spans[1] > 2.0 * max(spans[0], spans[2])
    assert -0.1 < float(np.min(first_vertices[:, 1])) < 0.15

    global_rotations = np.empty_like(result.local_rotations)
    positions = np.empty((motion.frame_count, 24, 3), dtype=np.float64)
    for joint_index, parent_index in enumerate(parents):
        if parent_index < 0:
            global_rotations[:, joint_index] = result.local_rotations[:, joint_index]
            positions[:, joint_index] = rest_joints[joint_index]
        else:
            global_rotations[:, joint_index] = (
                global_rotations[:, parent_index] @ result.local_rotations[:, joint_index]
            )
            offset = rest_joints[joint_index] - rest_joints[parent_index]
            positions[:, joint_index] = positions[:, parent_index] + np.einsum(
                "tij,j->ti", global_rotations[:, parent_index], offset
            )
    root_inverse = np.swapaxes(global_rotations[:, 0], -1, -2)
    knee_separation = np.einsum(
        "tij,tj->ti", root_inverse, positions[:, 4] - positions[:, 5]
    )[:, 0]
    ankle_separation = np.einsum(
        "tij,tj->ti", root_inverse, positions[:, 7] - positions[:, 8]
    )[:, 0]
    source_local = _source_local_rotations(skeleton, motion)
    source_global = _source_global_rotations(skeleton, source_local)

    # The source global is changed into native Y-up SMPL model coordinates
    # before it rotates model-space rest offsets.
    expected_first_spine_offset = np.einsum(
        "tij,j->ti",
        (
            profile.source_to_smpl[None]
            @ source_global["root"]
            @ profile.model_to_source[None]
        ),
        rest_joints[3] - rest_joints[0],
    )
    np.testing.assert_allclose(
        positions[:, 3] - positions[:, 0],
        expected_first_spine_offset,
        atol=1e-10,
    )
    assert float(positions[0, 3, 1] - positions[0, 0, 1]) > 0.08

    source_positions = _source_posed_endpoints(skeleton, source_global)
    source_root_inverse = np.swapaxes(source_global["root"], -1, -2)
    source_knee_separation = np.einsum(
        "tij,tj->ti",
        source_root_inverse,
        source_positions["lfemur"] - source_positions["rfemur"],
    )[:, 0]
    source_ankle_separation = np.einsum(
        "tij,tj->ti",
        source_root_inverse,
        source_positions["ltibia"] - source_positions["rtibia"],
    )[:, 0]
    np.testing.assert_allclose(knee_separation, source_knee_separation, atol=1e-10)
    np.testing.assert_allclose(ankle_separation, source_ankle_separation, atol=1e-10)
    assert result.metrics["lateral_span_pairs_legs"] == 3.0
    assert result.metrics["lateral_span_max_error_metres_legs"] < 1e-12
    assert float(np.min(knee_separation)) > 0.03
    assert float(np.mean(ankle_separation < 0.0)) < 0.01
