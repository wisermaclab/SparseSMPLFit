# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path
import json
import os

import numpy as np
import pytest
import yaml

from sparse2smpl.profile_fit import summarize_profile_limb_lengths
from sparse2smpl.profiles import evaluate_source_targets, load_profile
from sparse2smpl.skeleton_data import SkeletonDataset

RTPOSE_PROFILE = Path("profiles/rtpose.yaml")
RTPOSE_DATA = Path("data/RT-Pose/Train.json")
MMRADARPOSE_PROFILE = Path("profiles/mmradarpose.yaml")
SMPL_PROFILE = Path("profiles/smpl.yaml")
MMRADARPOSE_SAMPLE = Path(
    os.environ.get(
        "MMRADARPOSE_SAMPLE",
        "data/mmRadarPose_small/skeletons/skeleton_p1_an0_ac4_r0.npy",
    )
)


@pytest.mark.skipif(not RTPOSE_DATA.exists(), reason="RT-Pose data not present")
def test_rtpose_profile_dataset_loads_train_json():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, RTPOSE_DATA)
    frame = dataset.get_frame("10", "000500")

    assert frame.source_joints.shape == (15, 3)
    assert frame.subject_id == "subject_01"
    assert frame.source_frame_id == "000168"
    assert "subject_01" in dataset.subject_groups()




@pytest.mark.skipif(not MMRADARPOSE_SAMPLE.exists(), reason="mmRadarPose sample data not present")
def test_mmradarpose_npy_loader_extracts_metadata_and_applies_transform():
    profile = load_profile(MMRADARPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, MMRADARPOSE_SAMPLE)
    frame = dataset.get_frame("p1_an0_ac4_r0", "000000")
    raw = np.load(MMRADARPOSE_SAMPLE).reshape(-1, 26, 3)[0]

    targets = evaluate_source_targets(profile, frame.source_joints)
    pelvis = targets[profile.target_index["pelvis"]]

    assert frame.source_joints.shape == (26, 3)
    assert frame.subject_id == "p1"
    assert frame.source_frame_id is None
    assert frame.metadata["participant"] == "p1"
    assert frame.metadata["angle"] == "0"
    assert frame.metadata["activity"] == "4"
    assert frame.metadata["recording"] == "0"
    assert frame.metadata["source_layout"] == "hss26"
    assert pelvis.tolist() == pytest.approx([raw[0, 0], raw[0, 2], -raw[0, 1]])
    assert "spine3" not in profile.target_names


def test_mmradarpose_rejects_non_hss26_npy_layout(tmp_path):
    profile = load_profile(MMRADARPOSE_PROFILE)
    raw = np.arange(2 * 24 * 3, dtype=np.float64).reshape(2, 24, 3)
    path = tmp_path / "skeleton_p1_an0_ac4_r0.npy"
    np.save(path, raw.reshape(2, 72))

    with pytest.raises(ValueError, match="expects 26 joints, got 24"):
        SkeletonDataset.load(profile, path)


def test_npy_loader_supports_single_frame_joint_matrix(tmp_path):
    profile = load_profile(SMPL_PROFILE)
    raw = np.arange(24 * 3, dtype=np.float64).reshape(24, 3)
    path = tmp_path / "single_frame.npy"
    np.save(path, raw)

    dataset = SkeletonDataset.load(profile, path)
    frame = dataset.get_frame("single_frame", "000000")

    assert dataset.frame_ids("single_frame") == ["000000"]
    assert frame.metadata["source_layout"] == "smpl24"
    np.testing.assert_array_equal(frame.source_joints, raw)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_npy_loader_rejects_non_finite_coordinates(tmp_path, invalid):
    profile = load_profile(SMPL_PROFILE)
    raw = np.zeros((1, 24, 3), dtype=np.float64)
    raw[0, 3, 1] = invalid
    path = tmp_path / "invalid.npy"
    np.save(path, raw)

    with pytest.raises(ValueError, match="non-finite joint coordinates"):
        SkeletonDataset.load(profile, path)


def test_rtpose_loader_preserves_radar_frame_id(tmp_path):
    profile = load_profile(RTPOSE_PROFILE)
    path = tmp_path / "rtpose.json"
    path.write_text(
        json.dumps(
            {
                "sequence": {
                    "sample": [
                        {
                            "Radar_frameID": "radar-0042",
                            "pose": np.zeros((15, 3), dtype=np.float64).tolist(),
                        }
                    ]
                }
            }
        )
    )

    frame = SkeletonDataset.load(profile, path).get_frame("sequence", "sample")

    assert frame.source_frame_id == "radar-0042"


def test_rtpose_loader_rejects_non_finite_coordinates(tmp_path):
    profile = load_profile(RTPOSE_PROFILE)
    pose = np.zeros((15, 3), dtype=np.float64)
    pose[4, 2] = np.nan
    path = tmp_path / "rtpose.json"
    path.write_text(json.dumps({"sequence": {"sample": [{"pose": pose.tolist()}]}}))

    with pytest.raises(ValueError, match="sequence sequence frame sample.*non-finite joint coordinates"):
        SkeletonDataset.load(profile, path)


def test_profile_shape_summary_uses_neutral_frame_selection(tmp_path):
    raw_profile = yaml.safe_load(MMRADARPOSE_PROFILE.read_text())
    raw_profile["shape_frame_selection"]["max_frames"] = 1
    profile_path = tmp_path / "mmradarpose.yaml"
    profile_path.write_text(yaml.safe_dump(raw_profile))
    profile = load_profile(profile_path)

    skeleton = np.stack(
        [
            _minimal_hss26_pose(knee_bend=False, elbow_bend=False),
            _minimal_hss26_pose(knee_bend=True, elbow_bend=False),
            _minimal_hss26_pose(knee_bend=False, elbow_bend=True),
        ],
        axis=0,
    )
    data_path = tmp_path / "skeleton_p1_an0_ac4_r0.npy"
    np.save(data_path, skeleton.reshape(3, 78))

    dataset = SkeletonDataset.load(profile, data_path)
    summary = summarize_profile_limb_lengths(dataset, ("p1_an0_ac4_r0",))

    assert summary.count == 1
    assert summary.selection_mode == "neutral_pose"
    assert summary.frame_ids == ("p1_an0_ac4_r0:000000",)


def _minimal_hss26_pose(*, knee_bend: bool, elbow_bend: bool) -> np.ndarray:
    joints = np.zeros((26, 3), dtype=np.float64)
    joints[0] = [0.0, 0.0, 0.0]
    joints[1] = [-0.15, 0.0, 0.0]
    joints[2] = [-0.15, 0.0, -0.5]
    joints[3] = ([0.25, 0.0, -0.5] if knee_bend else [-0.15, 0.0, -1.0])
    joints[4] = joints[3] + [0.0, 0.1, -0.1]
    joints[5] = joints[4] + [0.0, 0.1, 0.0]
    joints[6] = [0.15, 0.0, 0.0]
    joints[7] = [0.15, 0.0, -0.5]
    joints[8] = ([-0.25, 0.0, -0.5] if knee_bend else [0.15, 0.0, -1.0])
    joints[9] = joints[8] + [0.0, 0.1, -0.1]
    joints[10] = joints[9] + [0.0, 0.1, 0.0]
    joints[11] = [0.0, 0.0, 0.45]
    joints[12] = [0.0, 0.0, 0.9]
    joints[13] = [-0.1, 0.0, 0.9]
    joints[14] = [-0.35, 0.0, 0.9]
    joints[15] = [-0.65, 0.0, 0.9]
    joints[16] = ([-0.65, 0.3, 0.9] if elbow_bend else [-0.95, 0.0, 0.9])
    joints[17] = joints[16] + [-0.15, 0.0, 0.0]
    joints[18] = [0.1, 0.0, 0.9]
    joints[19] = [0.35, 0.0, 0.9]
    joints[20] = [0.65, 0.0, 0.9]
    joints[21] = ([0.65, 0.3, 0.9] if elbow_bend else [0.95, 0.0, 0.9])
    joints[22] = joints[21] + [0.15, 0.0, 0.0]
    joints[23] = [0.0, 0.0, 1.2]
    joints[24] = [0.0, 0.0, 1.45]
    joints[25] = [0.0, 0.0, 1.65]
    return joints
