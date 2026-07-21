# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

import json

import numpy as np
import pytest

from sparse2smpl.amass_io import write_amass_smpl
from sparse2smpl.bundle import (
    BundleFrameNotFoundError,
    RejectedBundleFrameError,
    resolve_bundle_frame,
)
from sparse2smpl.cli import main


def _write_segment(
    path,
    *,
    frame_ids,
    source_frame_ids,
    dataset_indices,
    source_times,
    bad_indices=(),
    bad_reasons=(),
):
    """Write a minimal positional segment used by resolver tests."""

    frame_count = len(frame_ids)
    write_amass_smpl(
        path,
        poses=np.zeros((frame_count, 72)),
        trans=np.zeros((frame_count, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=10.0,
        world_up_axis="z",
        world_forward_axis="-y",
        frame_ids=np.asarray(frame_ids),
        source_frame_ids=np.asarray(source_frame_ids),
        bad_frame_indices=np.asarray(bad_indices, dtype=np.int64),
        bad_frame_ids=np.asarray(
            [frame_ids[index] for index in bad_indices],
            dtype=str,
        ),
        bad_frame_reasons=np.asarray(bad_reasons, dtype=str),
        source_capture_times=np.asarray(source_times, dtype=np.float64),
        source_dataset_indices=np.asarray(dataset_indices, dtype=np.int64),
        source_start_time_seconds=np.asarray(source_times[0], dtype=np.float64),
        source_start_dataset_index=np.asarray(dataset_indices[0], dtype=np.int64),
        source_start_frame_id=np.asarray(source_frame_ids[0]),
    )


@pytest.fixture
def segmented_sequence(tmp_path):
    """Create two accepted clips separated by one rejected parent frame."""

    sequence_dir = tmp_path / "seq_186"
    _write_segment(
        sequence_dir / "segment_000" / "fit.npz",
        frame_ids=("000002", "000004"),
        source_frame_ids=("000001", "000002"),
        dataset_indices=(100, 101),
        source_times=(10.0, 10.1),
        bad_indices=(1,),
        bad_reasons=("persistent limb anomaly",),
    )
    _write_segment(
        sequence_dir / "segment_001" / "fit.npz",
        frame_ids=("000008", "000010"),
        source_frame_ids=("000004", "000005"),
        dataset_indices=(103, 104),
        source_times=(10.3, 10.4),
    )
    manifest = {
        "schema": "sparse2smpl.segmented_pose_manifest.v1",
        "parent_sequence_id": "186",
        "segments": [
            {
                "segment_id": "186_segment_000",
                "segment_index": 0,
                "output_path": "segment_000/fit.npz",
                "selected_start_index": 0,
                "selected_stop_index_exclusive": 2,
            },
            {
                "segment_id": "186_segment_001",
                "segment_index": 1,
                "output_path": "segment_001/fit.npz",
                "selected_start_index": 3,
                "selected_stop_index_exclusive": 5,
            },
        ],
        "rejected_frames": [
            {
                "selected_index": 2,
                "dataset_index": 102,
                "frame_id": "000006",
                "source_frame_id": "000003",
                "reason": "possible anatomical left/right label swap",
            }
        ],
    }
    manifest_path = sequence_dir / "segments.json"
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path


@pytest.mark.parametrize(
    ("query", "expected_local_index"),
    [
        ({"frame_id": "000008"}, 0),
        ({"source_frame_id": "000005"}, 1),
        ({"dataset_index": 104}, 1),
        ({"selected_index": 4}, 1),
    ],
)
def test_resolve_bundle_frame_finds_accepted_segment(
    segmented_sequence,
    query,
    expected_local_index,
):
    location = resolve_bundle_frame(segmented_sequence, **query)

    assert location.segment_id == "186_segment_001"
    assert location.segment_index == 1
    assert location.local_index == expected_local_index
    assert location.selected_index == 3 + expected_local_index
    assert location.dataset_index == 103 + expected_local_index
    assert location.clip_time_seconds == pytest.approx(0.1 * expected_local_index)
    assert location.source_capture_time_seconds == pytest.approx(
        10.3 + 0.1 * expected_local_index
    )
    assert location.motion_path.name == "fit.npz"


@pytest.mark.parametrize(
    "query",
    [
        {"frame_id": "000006"},
        {"source_frame_id": "000003"},
        {"dataset_index": 102},
        {"selected_index": 2},
    ],
)
def test_resolve_bundle_frame_rejects_manifest_rejected_frame(
    segmented_sequence,
    query,
):
    with pytest.raises(RejectedBundleFrameError) as raised:
        resolve_bundle_frame(segmented_sequence, **query)

    assert raised.value.as_dict()["status"] == "rejected"
    assert raised.value.as_dict()["rejection_source"] == "manifest_rejected_frame"


def test_resolve_bundle_frame_rejects_bad_frame_inside_segment(segmented_sequence):
    with pytest.raises(RejectedBundleFrameError) as raised:
        resolve_bundle_frame(segmented_sequence, frame_id="000004")

    payload = raised.value.as_dict()
    assert payload["status"] == "rejected"
    assert payload["rejection_source"] == "segment_bad_frame"
    assert payload["segment_id"] == "186_segment_000"
    assert payload["local_index"] == 1
    assert "persistent limb anomaly" in payload["reason"]


def test_resolve_bundle_frame_rejects_missing_or_ambiguous_query(segmented_sequence):
    with pytest.raises(ValueError, match="exactly one"):
        resolve_bundle_frame(segmented_sequence)
    with pytest.raises(ValueError, match="exactly one"):
        resolve_bundle_frame(
            segmented_sequence,
            frame_id="000008",
            dataset_index=103,
        )


def test_resolve_bundle_frame_reports_not_found(segmented_sequence):
    with pytest.raises(BundleFrameNotFoundError) as raised:
        resolve_bundle_frame(segmented_sequence, frame_id="999999")

    assert raised.value.as_dict()["status"] == "not_found"


def test_bundle_frame_cli_returns_accepted_location(segmented_sequence, capsys):
    exit_code = main(
        [
            "inspect",
            "bundle-frame",
            str(segmented_sequence),
            "--frame-id",
            "000008",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "accepted"
    assert payload["segment_id"] == "186_segment_001"
    assert payload["local_index"] == 0


def test_bundle_frame_cli_rejects_bad_frame(segmented_sequence, capsys):
    exit_code = main(
        [
            "inspect",
            "bundle-frame",
            str(segmented_sequence),
            "--frame-id",
            "000004",
        ]
    )

    assert exit_code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err)
    assert payload["status"] == "rejected"
    assert payload["rejection_source"] == "segment_bad_frame"
