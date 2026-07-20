# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path

import numpy as np
import pytest
import yaml

from sparse2smpl.profiles import (
    ProfileError,
    evaluate_source_targets,
    load_profile,
    root_frame_from_targets,
    transform_points,
)
from sparse2smpl.skeleton_data import SkeletonDataset

RTPOSE_PROFILE = Path("profiles/rtpose.yaml")
MMRADARPOSE_PROFILE = Path("profiles/mmradarpose.yaml")
SMPL_PROFILE = Path("profiles/smpl.yaml")
RTPOSE_DATA = Path("data/RT-Pose/Train.json")


def test_valid_profiles_load():
    rtpose = load_profile(RTPOSE_PROFILE)
    mmradarpose = load_profile(MMRADARPOSE_PROFILE)
    smpl = load_profile(SMPL_PROFILE)

    assert rtpose.name == "rtpose"
    assert rtpose.fit_defaults.shape_iterations == 300
    assert rtpose.fit_defaults.pose_iterations == 250
    assert rtpose.fit_defaults.pose_weights == {"latent": pytest.approx(0.0001)}
    assert rtpose.robust_fitting.isolated_target_weight == pytest.approx(0.15)
    assert rtpose.robust_fitting.max_downweighted_run == 2
    assert rtpose.robust_fitting.temporal_gap_factor == pytest.approx(2.0)
    assert rtpose.pose_analysis.enabled is True
    assert rtpose.pose_analysis.side_swap_detection is True
    assert rtpose.pose_analysis.camera_horizontal_axis == 0
    assert (
        rtpose.pose_analysis.side_profile_max_shoulder_projection_ratio
        == pytest.approx(0.5)
    )
    assert rtpose.pose_analysis.side_profile_bbox_width_ratio == pytest.approx(1.0)
    assert rtpose.pose_analysis.side_swap_vposer_energy_margin == pytest.approx(3.0)
    assert rtpose.visualization_reference_camera is None
    assert rtpose.shape_frame_selection.mode == "neutral_pose"
    assert rtpose.shape_frame_selection.max_frames == 80
    assert rtpose.dataset.frame_rate == pytest.approx(10.0)
    assert "Head" in rtpose.target_names
    assert mmradarpose.name == "mmradarpose"
    assert mmradarpose.fit_defaults.shape_iterations == 150
    assert mmradarpose.fit_defaults.pose_iterations == 500
    assert mmradarpose.fit_defaults.pose_weights == {"latent": pytest.approx(0.0001)}
    assert mmradarpose.robust_fitting.max_downweighted_run == 2
    assert mmradarpose.pose_analysis.enabled is False
    assert mmradarpose.pose_analysis.side_swap_detection is False
    assert mmradarpose.shape_frame_selection.mode == "neutral_pose"
    assert mmradarpose.shape_frame_selection.max_frames == 80
    assert mmradarpose.dataset.frame_rate == pytest.approx(15.0)
    assert "spine1" not in mmradarpose.target_names
    assert "spine3" not in mmradarpose.target_names
    assert mmradarpose.targets[mmradarpose.target_index["spine2"]].smpl.joint == "spine3"
    assert "pelvis_spine2" in {edge[0] for edge in mmradarpose.shape_limb_edges}
    assert "left_hand_end" in mmradarpose.target_names
    assert "right_hand_end" in mmradarpose.target_names
    assert "head_end" in mmradarpose.target_names
    assert mmradarpose.targets[mmradarpose.target_index["left_hand_end"]].smpl.kind == "mesh_vertex"
    assert mmradarpose.targets[mmradarpose.target_index["left_hand_end"]].smpl.vertex == 2469
    assert mmradarpose.targets[mmradarpose.target_index["right_hand_end"]].smpl.kind == "mesh_vertex"
    assert mmradarpose.targets[mmradarpose.target_index["right_hand_end"]].smpl.vertex == 5839
    assert [item.name for item in mmradarpose.vector_alignments] == [
        "right_wrist_hand_direction",
        "left_wrist_hand_direction",
    ]
    assert 10 not in mmradarpose.fixed_smpl_joints
    assert 11 not in mmradarpose.fixed_smpl_joints
    assert 12 not in mmradarpose.fixed_smpl_joints
    assert 15 not in mmradarpose.fixed_smpl_joints
    assert 20 not in mmradarpose.fixed_smpl_joints
    assert 21 not in mmradarpose.fixed_smpl_joints
    assert mmradarpose.fixed_smpl_joints == ()
    assert smpl.name == "smpl"
    assert smpl.fit_defaults.shape_iterations == 300
    assert smpl.fit_defaults.pose_iterations == 250
    assert smpl.joint_names[0] == "pelvis"
    assert smpl.joint_names[23] == "right_hand_end_effector"
    assert smpl.fixed_smpl_joints == ()


@pytest.mark.skipif(not RTPOSE_DATA.exists(), reason="RT-Pose data not present")
def test_rtpose_profile_preserves_coordinate_transform_and_root_frame():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, RTPOSE_DATA)
    frame = dataset.get_frame("10", "000500")

    targets = evaluate_source_targets(profile, frame.source_joints)
    transformed_source = transform_points(profile, frame.source_joints)

    np.testing.assert_allclose(targets, transformed_source)
    np.testing.assert_allclose(
        root_frame_from_targets(profile, targets),
        _expected_rtpose_root_frame(transformed_source),
    )


def test_profile_validation_rejects_duplicate_target_names(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["targets"][1]["name"] = raw["targets"][0]["name"]

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="targets.name.*duplicate"):
        load_profile(path)


def test_profile_validation_rejects_unknown_joint_reference(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["targets"][0]["source"]["joint"] = "Not_A_Joint"

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="unknown source joint"):
        load_profile(path)


def test_profile_validation_rejects_missing_keypoint_weight(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["keypoint_weights"].pop("Head")

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="keypoint_weights missing"):
        load_profile(path)


def test_profile_validation_rejects_nonpositive_keypoint_weight(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["keypoint_weights"]["Head"] = 0.0

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="keypoint_weights.Head.*positive"):
        load_profile(path)


def test_profile_validation_rejects_unknown_keypoint_weight(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["keypoint_weights"]["Not_A_Target"] = 1.0

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="keypoint_weights references unknown"):
        load_profile(path)


def test_profile_validation_rejects_invalid_bad_frame_bounds(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["bad_frame_limb_bounds"]["default"] = [1.0, 0.5]

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="bad_frame_limb_bounds.default.*lower < upper"):
        load_profile(path)


def test_profile_validation_rejects_unknown_bad_frame_limb_reference(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["bad_frame_limb_bounds"]["limbs"]["Not_A_Limb"] = [0.5, 2.0]

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="unknown diagnostic limbs"):
        load_profile(path)


def test_profile_validation_rejects_malformed_transform(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["coordinate_transform"]["axes"] = [0, 0, 1]

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="coordinate_transform"):
        load_profile(path)


@pytest.mark.parametrize("sign", [0.0, 2.0, float("nan"), float("inf")])
def test_profile_validation_rejects_non_unit_or_non_finite_transform_sign(tmp_path, sign):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["coordinate_transform"]["signs"][0] = sign

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=r"coordinate_transform\.signs.*\+1 or -1"):
        load_profile(path)


def test_profile_validation_rejects_reflecting_coordinate_transform(tmp_path):
    raw = _profile_yaml(SMPL_PROFILE)
    raw["coordinate_transform"]["signs"] = [-1, 1, 1]

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=r"proper rotation.*determinant \+1"):
        load_profile(path)


def test_profile_validation_rejects_unknown_shape_frame_angle_target(tmp_path):
    raw = _profile_yaml(MMRADARPOSE_PROFILE)
    raw["shape_frame_selection"]["angle_terms"][0]["joints"][0] = "not_a_target"

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="shape_frame_selection.*unknown target"):
        load_profile(path)


@pytest.mark.parametrize("field", ["weight", "degrees"])
def test_profile_validation_rejects_non_finite_neutral_angle_values(tmp_path, field):
    raw = _profile_yaml(MMRADARPOSE_PROFILE)
    raw["shape_frame_selection"]["angle_terms"][0][field] = float("nan")

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=rf"angle_terms\[0\]\.{field}.*finite"):
        load_profile(path)


def test_profile_validation_rejects_unknown_vector_alignment_target(tmp_path):
    raw = _profile_yaml(MMRADARPOSE_PROFILE)
    raw["vector_alignments"][0]["end"] = "not_a_target"

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="vector_alignments.*unknown target"):
        load_profile(path)


def test_profile_validation_rejects_non_finite_vector_alignment_weight(tmp_path):
    raw = _profile_yaml(MMRADARPOSE_PROFILE)
    raw["vector_alignments"][0]["weight"] = float("inf")

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=r"vector_alignments\[0\]\.weight.*finite"):
        load_profile(path)


@pytest.mark.parametrize(
    ("side", "kind", "parameter", "invalid"),
    [
        ("source", "lerp", "t", float("nan")),
        ("source", "extrapolate", "scale", float("inf")),
        ("smpl", "lerp", "t", float("-inf")),
        ("smpl", "extrapolate", "scale", "not-a-number"),
    ],
)
def test_profile_validation_rejects_non_finite_target_parameters(
    tmp_path, side, kind, parameter, invalid
):
    raw = _profile_yaml(RTPOSE_PROFILE)
    joints = ["Pelvis", "Thorax"] if side == "source" else ["pelvis", "neck"]
    raw["targets"][0][side] = {"kind": kind, "joints": joints, parameter: invalid}

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=rf"target Pelvis\.{side}\.{parameter}.*finite"):
        load_profile(path)


def test_profile_validation_rejects_duplicate_fixed_smpl_joints(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["fixed_smpl_joints"].append("left_foot")

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="fixed_smpl_joints.*duplicate"):
        load_profile(path)


@pytest.mark.parametrize("root_name", ["pelvis", "Pelvis", "root"])
def test_profile_validation_rejects_fixed_pelvis_or_root(tmp_path, root_name):
    raw = _profile_yaml(SMPL_PROFILE)
    raw["fixed_smpl_joints"] = [root_name]

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="fixed_smpl_joints.*pelvis/root"):
        load_profile(path)


def test_profile_validation_rejects_invalid_fit_defaults(tmp_path):
    raw = _profile_yaml(MMRADARPOSE_PROFILE)
    raw["fit_defaults"]["pose_iterations"] = 0

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="fit_defaults.pose_iterations"):
        load_profile(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("isolated_target_weight", 0.0, "isolated_target_weight"),
        ("isolated_target_weight", 1.1, "isolated_target_weight"),
        ("max_downweighted_run", -1, "max_downweighted_run"),
        ("temporal_gap_factor", 1.0, "temporal_gap_factor"),
        ("temporal_gap_factor", float("nan"), "temporal_gap_factor"),
    ],
)
def test_profile_validation_rejects_invalid_robust_fitting(
    tmp_path, field, value, message
):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["robust_fitting"][field] = value

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=message):
        load_profile(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("enabled", "yes", "enabled"),
        ("side_swap_detection", "yes", "side_swap_detection"),
        ("camera_horizontal_axis", 3, "camera_horizontal_axis"),
        (
            "side_profile_max_shoulder_projection_ratio",
            0.0,
            "side_profile_max_shoulder_projection_ratio",
        ),
        (
            "side_profile_max_shoulder_projection_ratio",
            1.1,
            "side_profile_max_shoulder_projection_ratio",
        ),
        ("side_profile_bbox_width_ratio", 0.0, "side_profile_bbox_width_ratio"),
        ("side_swap_vposer_energy_margin", -1.0, "side_swap_vposer_energy_margin"),
    ],
)
def test_profile_validation_rejects_invalid_pose_analysis(
    tmp_path, field, value, message
):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["pose_analysis"][field] = value

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=message):
        load_profile(path)


def test_side_swap_detection_requires_pose_analysis(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["pose_analysis"]["enabled"] = False

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="requires enabled: true"):
        load_profile(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("frame", "result_world", "frame must be model_world"),
        ("calibrated", True, "calibrated: false"),
        ("position", [0.0, 0.0], "position.*3 finite numbers"),
        ("up", [0.0, 0.0, 1.0], "up must not be parallel"),
        ("focal_px", 0.0, "focal_px must be positive"),
        ("reference_size", [320, 0], "two positive integers"),
    ],
)
def test_profile_validation_rejects_invalid_visualization_camera(
    tmp_path, field, value, message
):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["visualization"] = {
        "reference_camera": {
            "frame": "model_world",
            "calibrated": False,
            "position": [0.0, 0.0, -3.0],
            "target": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "focal_px": 200.0,
            "reference_size": [320, 240],
        }
    }
    raw["visualization"]["reference_camera"][field] = value
    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=message):
        load_profile(path)




@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ({"not_a_loss": 1.0}, "unknown weights"),
        ({"latent": -1.0}, "non-negative"),
        ({"latent": float("inf")}, "finite"),
    ],
)
def test_profile_validation_rejects_invalid_pose_weight_defaults(
    tmp_path, weights, message
):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["fit_defaults"]["pose_weights"] = weights

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match=message):
        load_profile(path)


@pytest.mark.parametrize("frame_rate", [0, -1, float("nan"), "not-a-rate"])
def test_profile_validation_rejects_invalid_frame_rate(tmp_path, frame_rate):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["dataset"]["frame_rate"] = frame_rate

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="dataset.frame_rate.*positive number"):
        load_profile(path)


def test_profile_validation_rejects_non_contiguous_joint_indices(tmp_path):
    raw = _profile_yaml(RTPOSE_PROFILE)
    raw["joint_names"].pop(3)

    path = _write_yaml(tmp_path, raw)

    with pytest.raises(ProfileError, match="joint_names indices"):
        load_profile(path)


def _profile_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _write_yaml(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _expected_rtpose_root_frame(points: np.ndarray) -> np.ndarray:
    up_hint = _normalize(points[7] - points[0])
    left_hint = _normalize((points[4] - points[1]) + (points[9] - points[12]))
    facing = _normalize(-np.cross(up_hint, left_hint))
    up = _normalize(up_hint - np.sum(up_hint * facing) * facing)
    left = _normalize(np.cross(up, facing))
    return np.stack([left, up, facing], axis=1)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        raise ValueError("cannot normalize a near-zero vector")
    return vector / norm
