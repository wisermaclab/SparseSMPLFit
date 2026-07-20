# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Generic skeleton dataset loaders selected by YAML profiles."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterator

import numpy as np
from numpy.typing import NDArray

from .profiles import SkeletonProfile


@dataclass(frozen=True)
class SkeletonFrame:
    """One validated source frame with identity and synchronization metadata."""

    profile: SkeletonProfile
    sequence_id: str
    frame_id: str
    subject_id: str
    source_frame_id: str | None
    source_joints: NDArray[np.float64]
    metadata: dict[str, str]


class SkeletonDataset:
    """In-memory profile-normalized skeleton dataset."""

    def __init__(self, profile: SkeletonProfile, frames_by_sequence: dict[str, list[SkeletonFrame]]):
        self.profile = profile
        self.frames_by_sequence = frames_by_sequence

    @classmethod
    def load(cls, profile: SkeletonProfile, path: str | Path) -> "SkeletonDataset":
        """Load source skeleton data using the loader declared by ``profile``.

        Args:
            profile: Validated dataset and target-mapping profile.
            path: RT-Pose JSON or NumPy sequence path expected by the loader.

        Returns:
            An in-memory dataset normalized to ``SkeletonFrame`` records.
        """

        if profile.dataset.loader == "rtpose_json":
            return cls._load_rtpose_json(profile, Path(path))
        if profile.dataset.loader == "npy_sequence":
            return cls._load_npy_sequence(profile, Path(path))
        raise ValueError(f"unsupported dataset loader {profile.dataset.loader!r}")

    def sequence_ids(self) -> list[str]:
        """Return sequence identifiers in deterministic numeric-aware order."""

        return sorted(self.frames_by_sequence, key=_sort_key)

    def frame_ids(self, sequence_id: str) -> list[str]:
        """Return stored frame identifiers for one sequence in capture order."""

        return [frame.frame_id for frame in self._sequence(sequence_id)]

    def iter_frames(self, sequence_ids: list[str] | tuple[str, ...] | None = None) -> Iterator[SkeletonFrame]:
        """Iterate frames from selected sequences, or every sequence when omitted."""

        ids = self.sequence_ids() if sequence_ids is None else list(sequence_ids)
        for sequence_id in ids:
            yield from self._sequence(sequence_id)

    def get_frame(self, sequence_id: str, frame_id: str) -> SkeletonFrame:
        """Return one frame by sequence and frame identifier.

        Raises:
            KeyError: If either identifier is absent.
        """

        for frame in self._sequence(sequence_id):
            if frame.frame_id == str(frame_id):
                return frame
        raise KeyError(f"unknown frame id {frame_id!r} for sequence {sequence_id!r}")

    def subject_groups(self) -> dict[str, tuple[str, ...]]:
        """Return subject identifiers mapped to their associated sequences."""

        # Explicit profile groups override inference because one subject may be
        # represented by several sequence identifiers with no filename cue.
        if self.profile.dataset.subject_groups:
            return self.profile.dataset.subject_groups
        groups: dict[str, list[str]] = {}
        for sequence_id, frames in self.frames_by_sequence.items():
            subject_id = frames[0].subject_id if frames else sequence_id
            groups.setdefault(subject_id, []).append(sequence_id)
        return {subject: tuple(sorted(seq_ids, key=_sort_key)) for subject, seq_ids in groups.items()}

    def summary(self) -> dict[str, dict[str, int | str]]:
        """Return JSON-ready frame and subject counts for each sequence."""

        output = {}
        for sequence_id in self.sequence_ids():
            frames = self._sequence(sequence_id)
            subject = frames[0].subject_id if frames else ""
            output[sequence_id] = {
                "frames": len(frames),
                "annotations": len(frames),
                "subject_id": subject,
            }
        return output

    def _sequence(self, sequence_id: str) -> list[SkeletonFrame]:
        try:
            return self.frames_by_sequence[str(sequence_id)]
        except KeyError as exc:
            raise KeyError(f"unknown sequence id {sequence_id!r}") from exc

    @staticmethod
    def _load_rtpose_json(profile: SkeletonProfile, path: Path) -> "SkeletonDataset":
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("RT-Pose JSON root must be a dictionary")
        # Flatten configured subject groups once for constant-time assignment as
        # the potentially large annotation file is traversed.
        groups = profile.dataset.subject_groups
        sequence_subject = {seq: subject for subject, seqs in groups.items() for seq in seqs}
        frames_by_sequence = {}
        for sequence_id in sorted(data, key=_sort_key):
            sequence = data[sequence_id]
            frames = []
            for frame_id in sorted(sequence, key=_sort_key):
                annotations = sequence[frame_id]
                # Multi-person and empty frames are outside the single-subject
                # fitting contract; skipping them is safer than choosing a person
                # based on unstable annotation order.
                if len(annotations) != 1:
                    continue
                annotation = annotations[0]
                joints = np.asarray(annotation["pose"], dtype=np.float64)
                if joints.shape != (len(profile.joint_names), 3):
                    raise ValueError(
                        f"{path}: sequence {sequence_id} frame {frame_id} has joints {joints.shape}, "
                        f"expected ({len(profile.joint_names)}, 3)"
                    )
                if not np.all(np.isfinite(joints)):
                    raise ValueError(
                        f"{path}: sequence {sequence_id} frame {frame_id} contains non-finite joint coordinates"
                    )
                frames.append(
                    SkeletonFrame(
                        profile=profile,
                        sequence_id=str(sequence_id),
                        frame_id=str(frame_id),
                        subject_id=sequence_subject.get(str(sequence_id), str(sequence_id)),
                        source_frame_id=_annotation_source_frame_id(annotation),
                        source_joints=joints,
                        metadata={},
                    )
                )
            frames_by_sequence[str(sequence_id)] = frames
        return SkeletonDataset(profile, frames_by_sequence)

    @staticmethod
    def _load_npy_sequence(profile: SkeletonProfile, path: Path) -> "SkeletonDataset":
        data = np.load(path)
        frames, layout = _coerce_npy_frames(profile, data, path)
        metadata = _parse_filename_metadata(profile, path)
        # mmRadarPose filenames carry subject/activity metadata while the stem
        # remains the stable sequence identifier exposed through the API.
        sequence_id = path.stem.removeprefix("skeleton_")
        subject_key = profile.dataset.subject_from
        subject_id = metadata.get(subject_key, sequence_id) if subject_key else sequence_id
        frame_items = [
            SkeletonFrame(
                profile=profile,
                sequence_id=sequence_id,
                frame_id=f"{idx:06d}",
                subject_id=subject_id,
                source_frame_id=None,
                source_joints=frame.astype(np.float64, copy=False),
                metadata={**metadata, "source_layout": layout, "source_path": str(path)},
            )
            for idx, frame in enumerate(frames)
        ]
        return SkeletonDataset(profile, {sequence_id: frame_items})


def _coerce_npy_frames(profile: SkeletonProfile, data: NDArray, path: Path) -> tuple[NDArray[np.float64], str]:
    arr = np.asarray(data, dtype=np.float64)
    # Accept the common single-frame and flattened-sequence layouts, then reduce
    # both to one canonical (T, J, 3) representation.
    if arr.ndim == 2 and arr.shape == (len(profile.joint_names), 3):
        arr = arr[None, ...]
    elif arr.ndim == 2 and arr.shape[1] % 3 == 0:
        joint_count = arr.shape[1] // 3
        arr = arr.reshape(arr.shape[0], joint_count, 3)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{path}: expected .npy skeleton data shaped (T,J,3) or (T,J*3), got {arr.shape}")
    layout = (
        profile.dataset.layouts.get(arr.shape[1], f"{arr.shape[1]}_joints")
        if profile.dataset.layouts
        else f"{arr.shape[1]}_joints"
    )
    if arr.shape[1] != len(profile.joint_names):
        raise ValueError(
            f"{path}: profile {profile.name!r} expects {len(profile.joint_names)} joints, got {arr.shape[1]}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{path}: .npy skeleton data contains non-finite joint coordinates")
    return arr, layout


def _parse_filename_metadata(profile: SkeletonProfile, path: Path) -> dict[str, str]:
    pattern = profile.dataset.filename_regex
    if not pattern:
        return {}
    match = re.match(pattern, path.name)
    if match is None:
        raise ValueError(f"{path}: filename does not match profile regex {pattern!r}")
    return {key: str(value) for key, value in match.groupdict().items()}


def _annotation_source_frame_id(annotation: dict) -> str | None:
    # Dataset revisions use several names for the synchronized sensor frame.
    for key in ("source_frame_id", "Radar_frameID", "frame_id", "FrameID"):
        if key in annotation:
            return str(annotation[key])
    return None


def _sort_key(value: str):
    text = str(value)
    # Numeric IDs sort by capture order (2 before 10); arbitrary labels retain
    # deterministic lexical ordering after all numeric identifiers.
    return (0, int(text)) if text.isdigit() else (1, text)
