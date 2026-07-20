# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

import json
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sparse2smpl.limbs import LimbLengthSummary
from sparse2smpl.amass_io import validate_amass_smpl
from sparse2smpl.cmu.rotations import axis_rotation, axis_angle_to_matrix
from sparse2smpl.pose_fit import (
    PoseFitResult,
    _apply_identity_rotations,
    _contiguous_time_segments,
    _normalized_time_deltas,
    _temporal_acceleration_loss,
    _temporal_velocity_loss,
    load_pose_result_npz,
    load_shape_npz,
    save_pose_result,
)
from sparse2smpl import profile_fit
from sparse2smpl.profile_fit import (
    _diagnose_profile_limb_outliers,
    _profile_smpl_target_pair,
    _profile_side_target_pairs,
    _side_profile_geometry,
    _side_swap_likelihood_mask,
    _short_true_runs,
    _selected_frame_positions,
    _valid_frame_runs,
    fit_profile_pose,
    fit_profile_pose_segments,
)
from sparse2smpl.profiles import evaluate_source_targets, load_profile
from sparse2smpl.shape_fit import ShapeFitResult
from sparse2smpl.skeleton_data import SkeletonDataset
from sparse2smpl.vposer import load_vposer

RTPOSE_PROFILE = Path("profiles/rtpose.yaml")
DATA = Path("data/RT-Pose/Train.json")
SMPL_ROOT = Path("models/smpl_models")
VPOSER = Path("models/vposer_v1_0/snapshots/TR00_E096.pt")
VPOSER_V2 = Path("models/vposer_v2_05/snapshots/V02_05_epoch=13_val_loss=0.03.ckpt")
SHAPE = Path("subject_shapes/subject_01_shape.npz")


@pytest.mark.skipif(not VPOSER.exists(), reason="VPoser checkpoint not present")
def test_load_vposer_v1_decodes_rotation_matrices():
    import torch

    model = load_vposer(VPOSER)
    with torch.no_grad():
        decoded = model.decode(torch.zeros(2, 32))

    assert decoded.shape == (2, 21, 3, 3)


@pytest.mark.skipif(not VPOSER_V2.exists(), reason="VPoser v2 checkpoint not present")
def test_load_vposer_v2_decodes_rotation_matrices():
    import torch

    model = load_vposer(VPOSER_V2)
    with torch.no_grad():
        decoded = model.decode(torch.zeros(2, 32))

    assert decoded.shape == (2, 21, 3, 3)


@pytest.mark.skipif(
    not DATA.exists() or not SMPL_ROOT.exists() or not VPOSER.exists() or not SHAPE.exists(),
    reason="RT-Pose, SMPL, VPoser, or shape artifact not present",
)
def test_fit_profile_pose_one_rtpose_frame_smoke():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    betas, gender = load_shape_npz(SHAPE)

    result = fit_profile_pose(
        dataset,
        "10",
        betas=betas,
        gender=gender,
        model_root=SMPL_ROOT,
        vposer_checkpoint=VPOSER,
        frame_ids=["000500"],
        iterations=1,
    )

    assert result.profile == "rtpose"
    assert result.poses.shape == (1, 72)
    assert result.trans.shape == (1, 3)
    assert result.frame_ids.tolist() == ["000500"]
    assert result.source_frame_ids.tolist() == ["000168"]
    assert result.times.tolist() == pytest.approx([0.0])
    assert result.mocap_framerate == pytest.approx(10.0)
    assert result.fitted_joints.shape == (1, 15, 3)
    assert result.root_joint_offset is not None
    assert result.root_joint_offset.shape == (3,)
    assert np.all(np.isfinite(result.root_joint_offset))
    assert result.target_joint_names.tolist() == list(profile.target_names)
    assert result.vposer_prior_energy.shape == (1,)
    assert result.vposer_prior_logprob.shape == (1,)
    assert result.fit_metrics["max_vposer_prior_energy"] >= 0.0
    assert result.fit_metrics["mean_root_facing_dot"] > 0.9
    assert result.fit_metrics["weight_root_facing"] == pytest.approx(1.0)


@pytest.mark.skipif(
    not DATA.exists() or not SMPL_ROOT.exists() or not VPOSER.exists() or not SHAPE.exists(),
    reason="RT-Pose, SMPL, VPoser, or shape artifact not present",
)
def test_fit_profile_pose_uses_profile_fixed_smpl_joints():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    betas, gender = load_shape_npz(SHAPE)

    result = fit_profile_pose(
        dataset,
        "10",
        betas=betas,
        gender=gender,
        model_root=SMPL_ROOT,
        vposer_checkpoint=VPOSER,
        frame_ids=["000500"],
        iterations=1,
    )
    poses = result.poses.reshape(-1, 24, 3)

    for joint_index in profile.fixed_smpl_joints:
        assert poses[0, joint_index].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


@pytest.mark.skipif(not DATA.exists(), reason="RT-Pose data not present")
def test_profile_limb_outlier_diagnosis_marks_seq0_bad_arm_frame():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    frames = list(dataset.iter_frames(("0",)))

    dropped = _diagnose_profile_limb_outliers(profile, frames)

    dropped_by_id = {frame.frame_id: reason for frame, reason in dropped}
    assert {"000035", "000038", "000569", "000572", "000578", "000584", "000587"} <= set(dropped_by_id)
    assert "right_upper_arm" in dropped_by_id["000038"]
    assert "right_forearm" in dropped_by_id["000038"]
    assert "left_upper_arm" in dropped_by_id["000578"]


@pytest.mark.skipif(
    not DATA.exists() or not SMPL_ROOT.exists() or not VPOSER.exists() or not SHAPE.exists(),
    reason="RT-Pose, SMPL, VPoser, or shape artifact not present",
)
def test_fit_profile_pose_keeps_limb_outlier_frames_and_records_diagnosis(tmp_path):
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    betas, gender = load_shape_npz(SHAPE)

    result = fit_profile_pose(
        dataset,
        "0",
        betas=betas,
        gender=gender,
        model_root=SMPL_ROOT,
        vposer_checkpoint=VPOSER,
        frame_ids=["000032", "000035", "000038"],
        iterations=1,
    )
    output_path = tmp_path / "fit.npz"
    save_pose_result(result, output_path)

    assert result.poses.shape[0] == 3
    assert result.times.tolist() == pytest.approx([0.0, 0.1, 0.2])
    assert result.mocap_framerate == pytest.approx(10.0)
    assert "000038" in set(result.frame_ids.astype(str))
    assert "000038" in set(result.bad_frame_ids.astype(str))
    assert result.bad_frame_indices[
        result.bad_frame_ids.astype(str).tolist().index("000038")
    ] == 2
    assert len(result.dropped_frame_ids) == 0
    assert result.fit_metrics["dropped_frames"] == pytest.approx(0.0)
    assert result.fit_metrics["bad_frames"] >= 1.0
    assert (tmp_path / "bad_frames.json").exists()
    with np.load(output_path, allow_pickle=False) as data:
        bad_ids = data["bad_frame_ids"].astype(str).tolist()
        bad_indices = data["bad_frame_indices"].tolist()
        assert bad_indices[bad_ids.index("000038")] == 2
    diagnosis = json.loads((tmp_path / "bad_frames.json").read_text())
    entry = next(item for item in diagnosis["bad_frames"] if item["frame_id"] == "000038")
    assert entry["frame_index"] == 2


@pytest.mark.skipif(
    not DATA.exists() or not SMPL_ROOT.exists() or not VPOSER.exists() or not SHAPE.exists(),
    reason="RT-Pose, SMPL, VPoser, or shape artifact not present",
)
def test_fit_profile_pose_marks_low_vposer_prior_without_refit():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    betas, gender = load_shape_npz(SHAPE)

    result = fit_profile_pose(
        dataset,
        "10",
        betas=betas,
        gender=gender,
        model_root=SMPL_ROOT,
        vposer_checkpoint=VPOSER,
        frame_ids=["000500"],
        iterations=1,
        vposer_prior_logprob_threshold=0.0,
    )

    assert result.poses.shape[0] == 1
    assert result.frame_ids.tolist() == ["000500"]
    assert result.bad_frame_ids.tolist() == ["000500"]
    assert "vposer_prior_logprob" in result.bad_frame_reasons[0]
    assert result.fit_metrics["vposer_prior_filter_bad_frames"] == pytest.approx(1.0)




@pytest.mark.skipif(not DATA.exists(), reason="RT-Pose data not present")
def test_profile_limb_outlier_diagnosis_marks_seq10_compressed_shoulder_frame():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    frames = list(dataset.iter_frames(("10",)))

    dropped = _diagnose_profile_limb_outliers(profile, frames)
    dropped_by_id = {frame.frame_id: reason for frame, reason in dropped}

    assert "000599" in dropped_by_id
    assert "right_clavicle" in dropped_by_id["000599"]


def test_normalized_time_deltas_use_frame_id_spacing():
    deltas = _normalized_time_deltas([2.0, 5.0, 8.0, 38.0])

    assert deltas.tolist() == pytest.approx([1.0, 1.0, 10.0])


def test_time_segments_split_large_frame_gaps():
    segments = _contiguous_time_segments([2.0, 5.0, 8.0, 38.0, 41.0])

    assert segments == [(0, 3), (3, 5)]
    assert _contiguous_time_segments(
        [2.0, 5.0, 8.0, 38.0, 41.0],
        max_normalized_gap=10.0,
    ) == [(0, 5)]


def test_short_outlier_runs_never_select_persistent_bad_intervals():
    mask = np.asarray(
        [False, True, False, True, True, False, True, True, True, False]
    )

    selected = _short_true_runs(mask, max_run=2)

    assert selected.tolist() == [
        False,
        True,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]


def test_profile_side_pairs_are_inferred_from_smpl_correspondences():
    profile = load_profile(RTPOSE_PROFILE)
    pairs = _profile_side_target_pairs(profile)

    assert {
        (profile.target_names[left], profile.target_names[right])
        for left, right in pairs
    } == {
        ("Left_Hip", "Right_Hip"),
        ("Left_Knee", "Right_Knee"),
        ("Left_Ankle", "Right_Ankle"),
        ("Left_Shoulder", "Right_Shoulder"),
        ("Left_Elbow", "Right_Elbow"),
        ("Left_Wrist", "Right_Wrist"),
    }


def test_side_swap_likelihood_requires_material_vposer_improvement():
    mask, improvement = _side_swap_likelihood_mask(
        np.asarray([10.0, 10.0, 10.0]),
        np.asarray([8.0, 7.0, 6.0]),
        margin=3.0,
    )

    assert improvement.tolist() == pytest.approx([2.0, 3.0, 4.0])
    assert mask.tolist() == [False, False, True]


def test_valid_frame_runs_split_rejections_and_source_gaps():
    runs = _valid_frame_runs(
        np.asarray([False, False, True, True, False, False, False]),
        (0, 5),
    )

    assert runs == [(0, 1), (1, 2), (4, 6), (6, 7)]


@pytest.mark.skipif(not DATA.exists(), reason="RT-Pose data not present")
def test_rtpose_side_profile_gate_uses_projected_over_3d_shoulder_width():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    frames = list(dataset.iter_frames(("186",)))
    targets = np.stack(
        [evaluate_source_targets(profile, frame.source_joints) for frame in frames]
    )
    shoulder_pair = _profile_smpl_target_pair(profile, 16, 17)
    assert shoulder_pair is not None
    result = SimpleNamespace(target_joints=targets, fitted_joints=targets)

    geometry = _side_profile_geometry(
        result,
        shoulder_pair,
        horizontal_axis=profile.pose_analysis.camera_horizontal_axis,
    )
    ratios = geometry["shoulder_projection_ratio"]

    assert ratios[53] > profile.pose_analysis.side_profile_max_shoulder_projection_ratio
    assert np.all(
        ratios[54:71]
        <= profile.pose_analysis.side_profile_max_shoulder_projection_ratio
    )
    assert ratios[71] > profile.pose_analysis.side_profile_max_shoulder_projection_ratio


@pytest.mark.skipif(not DATA.exists(), reason="RT-Pose data not present")
def test_segmented_rtpose_fit_rejects_side_swap_run_and_preserves_holes(
    monkeypatch,
    tmp_path,
):
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    all_frames = list(dataset.iter_frames(("186",)))
    index_by_id = {frame.frame_id: index for index, frame in enumerate(all_frames)}

    def fake_fit(dataset_arg, sequence_id, **kwargs):
        selected = [
            dataset_arg.get_frame(sequence_id, frame_id)
            for frame_id in kwargs["frame_ids"]
        ]
        targets = np.stack(
            [evaluate_source_targets(profile, frame.source_joints) for frame in selected]
        )
        original_indices = np.asarray(
            [index_by_id[frame.frame_id] for frame in selected]
        )
        suspect = (original_indices >= 54) & (original_indices < 71)
        swapped = bool(kwargs.get("_target_side_swap_pairs"))
        energy = np.where(suspect, 0.0 if swapped else 10.0, 1.0)
        frame_count, target_count = targets.shape[:2]
        return PoseFitResult(
            poses=np.zeros((frame_count, 72)),
            trans=np.zeros((frame_count, 3)),
            betas=np.zeros(10),
            gender="neutral",
            frame_ids=np.asarray([frame.frame_id for frame in selected]),
            source_frame_ids=np.asarray(
                [frame.source_frame_id or "" for frame in selected]
            ),
            target_joints=targets,
            fitted_joints=targets,
            facing=np.zeros((frame_count, 3)),
            root_facing_dot=np.ones(frame_count),
            vposer_prior_energy=energy,
            vposer_prior_logprob=-energy,
            per_joint_errors=np.zeros((frame_count, target_count)),
            bad_frame_ids=np.asarray([], dtype=str),
            bad_frame_reasons=np.asarray([], dtype=str),
            dropped_frame_ids=np.asarray([], dtype=str),
            dropped_frame_reasons=np.asarray([], dtype=str),
            fit_metrics={},
            profile=profile.name,
            source_sequence_id=sequence_id,
            subject_id="subject_04",
            times=np.arange(frame_count, dtype=np.float64) / 10.0,
            mocap_framerate=10.0,
            root_joint_offset=np.zeros(3),
        )

    saved_results = []
    monkeypatch.setattr(profile_fit, "fit_profile_pose", fake_fit)
    monkeypatch.setattr(
        profile_fit,
        "save_pose_result",
        lambda fitted, output_path: saved_results.append((fitted, output_path)),
    )

    result = fit_profile_pose_segments(
        dataset,
        "186",
        betas=np.zeros(10),
        gender="neutral",
        output_dir=tmp_path,
        iterations=1,
    )

    assert [item.selected_index for item in result.rejected_frames] == list(
        range(54, 71)
    )
    assert [
        (segment.selected_start_index, segment.selected_stop_index)
        for segment in result.segments
    ] == [(0, 29), (29, 32), (32, 54), (71, 81), (81, 132), (132, 135)]
    manifest = json.loads(result.manifest_path.read_text())
    assert len(manifest["segments"]) == 6
    assert len(manifest["rejected_frames"]) == 17
    assert manifest["segments"][4]["parent_time_start_seconds"] == pytest.approx(14.3)
    fifth_result = saved_results[4][0]
    fifth_manifest = manifest["segments"][4]
    assert fifth_result.source_capture_times[0] == pytest.approx(14.3)
    assert fifth_result.source_capture_times[-1] == pytest.approx(
        fifth_manifest["parent_time_end_seconds"]
    )
    assert fifth_result.source_dataset_indices[0] == fifth_manifest["dataset_start_index"]
    assert fifth_result.source_dataset_indices[-1] == fifth_manifest["dataset_end_index"]
    assert manifest["timing_policy"].endswith(
        "no interpolation or time compression across rejected frames or source gaps"
    )


@pytest.mark.skipif(not DATA.exists(), reason="RT-Pose data not present")
def test_disabled_pose_analysis_uses_one_pose_fit_without_swap_or_refit(
    monkeypatch,
    tmp_path,
):
    original_profile = load_profile(RTPOSE_PROFILE)
    clean_profile = replace(
        original_profile,
        pose_analysis=replace(
            original_profile.pose_analysis,
            enabled=False,
            side_swap_detection=False,
        ),
    )
    original_dataset = SkeletonDataset.load(original_profile, DATA)
    frames = [
        replace(frame, profile=clean_profile)
        for frame in list(original_dataset.iter_frames(("186",)))[:3]
    ]
    dataset = SkeletonDataset(clean_profile, {"186": frames})
    calls = []

    def fake_fit(dataset_arg, sequence_id, **kwargs):
        calls.append(kwargs)
        return replace(
            _minimal_pose_result(),
            frame_ids=np.asarray(kwargs["frame_ids"]),
            source_sequence_id=sequence_id,
            subject_id="subject_04",
        )

    monkeypatch.setattr(profile_fit, "fit_profile_pose", fake_fit)
    monkeypatch.setattr(profile_fit, "save_pose_result", lambda *args: None)

    result = fit_profile_pose_segments(
        dataset,
        "186",
        betas=np.zeros(10),
        gender="neutral",
        output_dir=tmp_path,
        iterations=1,
    )

    assert len(calls) == 1
    assert calls[0]["apply_pose_analysis"] is False
    assert calls[0]["progress_label"] == "pose fit"
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["pose_analysis"]["enabled"] is False
    assert manifest["pose_analysis"]["side_swap_detection"] is False


def test_temporal_losses_ignore_declared_segment_breaks():
    torch = pytest.importorskip("torch")
    values = torch.as_tensor([[0.0], [1.0], [101.0], [102.0]])
    deltas = torch.ones(3)
    transitions = torch.as_tensor([1.0, 0.0, 1.0])

    velocity = _temporal_velocity_loss(
        values,
        deltas,
        transition_weights=transitions,
    )
    acceleration = _temporal_acceleration_loss(
        values,
        deltas,
        transition_weights=transitions,
    )

    assert float(velocity) == pytest.approx(1.0)
    assert float(acceleration) == pytest.approx(0.0)


def test_selected_frame_positions_require_uniform_source_stride():
    dataset = SimpleNamespace(frame_ids=lambda sequence_id: ["a", "b", "c", "d", "e"])
    frames = [SimpleNamespace(frame_id=value) for value in ("a", "c", "e")]

    positions, stride = _selected_frame_positions(dataset, "sequence", frames)
    assert positions.tolist() == [0, 2, 4]
    assert stride == 2

    irregular = [SimpleNamespace(frame_id=value) for value in ("a", "b", "d")]
    with pytest.raises(ValueError, match="uniform source-position stride"):
        _selected_frame_positions(dataset, "sequence", irregular)


def test_pose_result_round_trip_preserves_amass_timing(tmp_path):
    output_path = tmp_path / "fit.npz"
    save_pose_result(_minimal_pose_result(), output_path)

    with np.load(output_path, allow_pickle=False) as data:
        assert data["times"].tolist() == pytest.approx([0.0, 0.1, 0.2])
        assert float(data["mocap_framerate"]) == pytest.approx(10.0)
        assert float(data["mocap_time_length"]) == pytest.approx(0.3)
        assert data["output_format"].item() == "amass_style_base_smpl_72"
        assert data["surface_model_type"].item() == "smpl"
        assert data["world_up_axis"].item() == "z"
        assert data["world_forward_axis"].item() == "-y"
        np.testing.assert_allclose(
            axis_angle_to_matrix(data["poses"][:, :3]),
            np.repeat(axis_rotation("x", np.pi / 2.0)[None], 3, axis=0),
            atol=1e-12,
        )
        assert data["facing"].shape == (3, 3)
        assert all(not data[name].dtype.hasobject for name in data.files)

    summary = validate_amass_smpl(output_path)
    assert summary["pose_dimension"] == 72
    assert summary["duration_seconds"] == pytest.approx(0.3)

    loaded = load_pose_result_npz(output_path)
    assert loaded.times.tolist() == pytest.approx([0.0, 0.1, 0.2])
    assert loaded.mocap_framerate == pytest.approx(10.0)
    np.testing.assert_array_equal(loaded.facing, np.zeros((3, 3)))


def test_pose_result_round_trip_preserves_parent_recording_timing(tmp_path):
    output_path = tmp_path / "fit.npz"
    result = replace(
        _minimal_pose_result(),
        source_frame_ids=np.asarray(["camera_126", "camera_129", "camera_132"]),
        source_capture_times=np.asarray([4.2, 4.3, 4.4]),
        source_dataset_indices=np.asarray([42, 43, 44], dtype=np.int64),
    )
    save_pose_result(result, output_path)

    with np.load(output_path, allow_pickle=False) as data:
        # AMASS clip time remains local even though source time is absolute.
        assert data["times"].tolist() == pytest.approx([0.0, 0.1, 0.2])
        assert data["source_capture_times"].tolist() == pytest.approx([4.2, 4.3, 4.4])
        assert data["source_dataset_indices"].tolist() == [42, 43, 44]
        assert float(data["source_start_time_seconds"]) == pytest.approx(4.2)
        assert int(data["source_start_dataset_index"]) == 42
        assert data["source_start_frame_id"].item() == "camera_126"

    validate_amass_smpl(output_path)
    loaded = load_pose_result_npz(output_path)
    assert loaded.source_capture_times.tolist() == pytest.approx([4.2, 4.3, 4.4])
    assert loaded.source_dataset_indices.tolist() == [42, 43, 44]


def test_pose_result_serializer_rejects_incomplete_parent_timing(tmp_path):
    with pytest.raises(ValueError, match="must be provided together"):
        save_pose_result(
            replace(
                _minimal_pose_result(),
                source_capture_times=np.asarray([4.2, 4.3, 4.4]),
            ),
            tmp_path / "fit.npz",
        )


def test_pose_result_loader_rejects_stale_bad_frame_indices(tmp_path):
    output_path = tmp_path / "fit.npz"
    result = replace(
        _minimal_pose_result(),
        bad_frame_ids=np.asarray(["000005"]),
        bad_frame_reasons=np.asarray(["test diagnosis"]),
    )
    save_pose_result(result, output_path)
    with np.load(output_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    arrays["bad_frame_indices"] = np.asarray([2], dtype=np.int64)
    np.savez_compressed(output_path, **arrays)

    with pytest.raises(ValueError, match="bad_frame_indices must match"):
        load_pose_result_npz(output_path)


def test_pose_result_serializer_rotates_all_world_space_arrays(tmp_path):
    output_path = tmp_path / "fit.npz"
    result = _minimal_pose_result()
    world_values = np.tile(np.asarray([1.0, 2.0, 3.0]), (3, 1))
    target_joints = np.repeat(world_values[:, None, :], 2, axis=1)
    save_pose_result(
        replace(
            result,
            trans=world_values,
            target_joints=target_joints,
            fitted_joints=target_joints,
            facing=world_values,
        ),
        output_path,
    )

    expected_vectors = np.tile(np.asarray([1.0, -3.0, 2.0]), (3, 1))
    with np.load(output_path, allow_pickle=False) as data:
        np.testing.assert_allclose(data["trans"], expected_vectors)
        np.testing.assert_allclose(data["facing"], expected_vectors)
        np.testing.assert_allclose(
            data["target_joints"],
            np.repeat(expected_vectors[:, None, :], 2, axis=1),
        )
        np.testing.assert_allclose(data["fitted_joints"], data["target_joints"])


def test_pose_result_serializer_derives_uniform_times_from_frame_rate(tmp_path):
    output_path = tmp_path / "fit.npz"
    save_pose_result(_minimal_pose_result(times=None), output_path)

    with np.load(output_path, allow_pickle=False) as data:
        assert data["times"].tolist() == pytest.approx([0.0, 0.1, 0.2])


def test_pose_result_serializer_requires_frame_rate(tmp_path):
    with pytest.raises(ValueError, match="dataset.frame_rate"):
        save_pose_result(
            _minimal_pose_result(mocap_framerate=None),
            tmp_path / "fit.npz",
        )


def test_pose_result_serializer_rejects_nonfinite_scientific_arrays(tmp_path):
    result = _minimal_pose_result()
    with pytest.raises(ValueError, match="poses/trans contain non-finite"):
        save_pose_result(
            replace(result, poses=np.full((3, 72), np.nan)),
            tmp_path / "fit.npz",
        )
    with pytest.raises(ValueError, match="target_joints contains non-finite"):
        save_pose_result(
            replace(result, target_joints=np.full((3, 2, 3), np.inf)),
            tmp_path / "fit.npz",
        )
    with pytest.raises(ValueError, match="fit_metrics"):
        save_pose_result(
            replace(result, fit_metrics={"loss": np.nan}),
            tmp_path / "fit.npz",
        )


def test_pose_result_serializer_rejects_timing_inconsistent_with_framerate(tmp_path):
    with pytest.raises(ValueError, match="consistent with mocap_framerate"):
        save_pose_result(
            _minimal_pose_result(times=(0.0, 0.1, 0.25), mocap_framerate=10.0),
            tmp_path / "fit.npz",
        )


def test_pose_result_loader_rejects_partial_timing_contract(tmp_path):
    output_path = tmp_path / "fit.npz"
    save_pose_result(_minimal_pose_result(), output_path)
    with np.load(output_path, allow_pickle=False) as archive:
        payload = {name: np.asarray(archive[name]) for name in archive.files}
    payload.pop("mocap_time_length")
    np.savez_compressed(output_path, **payload)

    with pytest.raises(ValueError, match="timed pose archive is missing"):
        load_pose_result_npz(output_path)


def test_fixed_joint_application_rejects_pelvis_and_duplicates():
    torch = pytest.importorskip("torch")
    body_pose = torch.eye(3).view(1, 1, 3, 3).repeat(1, 23, 1, 1)

    with pytest.raises(ValueError, match="body joint"):
        _apply_identity_rotations(body_pose, (0,))
    with pytest.raises(ValueError, match="duplicate"):
        _apply_identity_rotations(body_pose, (1, 1))


@pytest.mark.skipif(not DATA.exists(), reason="RT-Pose data not present")
def test_fit_profile_sequence_fits_shape_from_selected_sequence(monkeypatch, tmp_path):
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, DATA)
    calls = {}

    def fake_fit_profile_shape(dataset_arg, sequence_ids, **kwargs):
        calls["shape_sequence_ids"] = sequence_ids
        return ShapeFitResult(
            betas=np.zeros(10, dtype=np.float64),
            gender="neutral",
            source_sequences=tuple(sequence_ids),
            limb_length_observations=LimbLengthSummary(
                count=0,
                median={},
                mean={},
                mad={},
                frame_ids=(),
                selection_mode="test",
            ),
            fitted_limb_lengths={},
            fit_metrics={},
        )

    def fake_fit_profile_pose(dataset_arg, sequence_id, *, betas, gender, **kwargs):
        target_count = len(profile.target_names)
        return PoseFitResult(
            poses=np.zeros((1, 72), dtype=np.float64),
            trans=np.zeros((1, 3), dtype=np.float64),
            betas=np.asarray(betas, dtype=np.float64),
            gender=gender,
            frame_ids=np.asarray(["000000"]),
            source_frame_ids=np.asarray([""]),
            target_joints=np.zeros((1, target_count, 3), dtype=np.float64),
            fitted_joints=np.zeros((1, target_count, 3), dtype=np.float64),
            facing=np.zeros((1, 3), dtype=np.float64),
            root_facing_dot=np.ones(1, dtype=np.float64),
            vposer_prior_energy=np.zeros(1, dtype=np.float64),
            vposer_prior_logprob=np.zeros(1, dtype=np.float64),
            per_joint_errors=np.zeros((1, target_count), dtype=np.float64),
            bad_frame_ids=np.asarray([], dtype=str),
            bad_frame_reasons=np.asarray([], dtype=str),
            dropped_frame_ids=np.asarray([], dtype=str),
            dropped_frame_reasons=np.asarray([], dtype=str),
            fit_metrics={},
            profile=profile.name,
            source_joint_names=np.asarray(profile.joint_names),
            target_joint_names=np.asarray(profile.target_names),
            source_sequence_id=sequence_id,
            subject_id="subject_01",
            times=np.asarray([0.0]),
            mocap_framerate=10.0,
        )

    monkeypatch.setattr(profile_fit, "fit_profile_shape", fake_fit_profile_shape)
    monkeypatch.setattr(profile_fit, "fit_profile_pose", fake_fit_profile_pose)
    monkeypatch.setattr(profile_fit, "save_shape_result", lambda *args, **kwargs: None)
    monkeypatch.setattr(profile_fit, "save_pose_result", lambda *args, **kwargs: None)

    shape_result, _, _ = profile_fit.fit_profile_sequence(
        profile,
        dataset,
        "0",
        model_root=SMPL_ROOT,
        vposer_checkpoint=VPOSER,
        output_dir=tmp_path,
    )

    assert calls["shape_sequence_ids"] == ("0",)
    assert shape_result.source_sequences == ("0",)


def _minimal_pose_result(
    *,
    times=(0.0, 0.1, 0.2),
    mocap_framerate=10.0,
) -> PoseFitResult:
    frame_count = 3
    target_count = 2
    return PoseFitResult(
        poses=np.zeros((frame_count, 72), dtype=np.float64),
        trans=np.zeros((frame_count, 3), dtype=np.float64),
        betas=np.zeros(10, dtype=np.float64),
        gender="neutral",
        frame_ids=np.asarray(["000002", "000005", "000008"]),
        source_frame_ids=np.asarray(["", "", ""]),
        target_joints=np.zeros((frame_count, target_count, 3), dtype=np.float64),
        fitted_joints=np.zeros((frame_count, target_count, 3), dtype=np.float64),
        facing=np.zeros((frame_count, 3), dtype=np.float64),
        root_facing_dot=np.ones(frame_count, dtype=np.float64),
        vposer_prior_energy=np.zeros(frame_count, dtype=np.float64),
        vposer_prior_logprob=np.zeros(frame_count, dtype=np.float64),
        per_joint_errors=np.zeros((frame_count, target_count), dtype=np.float64),
        bad_frame_ids=np.asarray([], dtype=str),
        bad_frame_reasons=np.asarray([], dtype=str),
        dropped_frame_ids=np.asarray([], dtype=str),
        dropped_frame_reasons=np.asarray([], dtype=str),
        fit_metrics={},
        target_joint_names=np.asarray(["pelvis", "head"]),
        times=None if times is None else np.asarray(times, dtype=np.float64),
        mocap_framerate=mocap_framerate,
        root_joint_offset=np.zeros(3, dtype=np.float64),
    )
