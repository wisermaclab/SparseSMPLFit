# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Resolve requested source frames against segmented positional-fit outputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .amass_io import validate_amass_smpl


MANIFEST_SCHEMA = "sparse2smpl.segmented_pose_manifest.v1"
_QUERY_FIELDS = (
    "frame_id",
    "source_frame_id",
    "dataset_index",
    "selected_index",
)


@dataclass(frozen=True)
class BundleFrameLocation:
    """Location and timing of one accepted frame in an emitted motion clip."""

    manifest_path: Path
    motion_path: Path
    segment_id: str
    segment_index: int
    local_index: int
    selected_index: int
    dataset_index: int
    frame_id: str
    source_frame_id: str
    clip_time_seconds: float
    source_capture_time_seconds: float

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation for CLI and bundle tools."""

        return {
            "status": "accepted",
            "manifest": str(self.manifest_path),
            "motion_path": str(self.motion_path),
            "segment_id": self.segment_id,
            "segment_index": self.segment_index,
            "local_index": self.local_index,
            "selected_index": self.selected_index,
            "dataset_index": self.dataset_index,
            "frame_id": self.frame_id,
            "source_frame_id": self.source_frame_id,
            "clip_time_seconds": self.clip_time_seconds,
            "source_capture_time_seconds": self.source_capture_time_seconds,
        }


class BundleFrameResolutionError(ValueError):
    """Base class for a requested frame that cannot be returned to a bundle."""

    status = "error"

    def __init__(
        self,
        message: str,
        *,
        query_field: str,
        query_value: str | int,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.query_field = query_field
        self.query_value = query_value
        self.details = dict(details or {})

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable failure payload."""

        return {
            "status": self.status,
            "query": {self.query_field: self.query_value},
            "reason": str(self),
            **self.details,
        }


class RejectedBundleFrameError(BundleFrameResolutionError):
    """Raised when a requested frame is rejected or diagnosed as bad."""

    status = "rejected"


class BundleFrameNotFoundError(BundleFrameResolutionError):
    """Raised when no rejected record or emitted segment contains a frame."""

    status = "not_found"


def resolve_bundle_frame(
    manifest_path: str | Path,
    *,
    frame_id: str | None = None,
    source_frame_id: str | None = None,
    dataset_index: int | None = None,
    selected_index: int | None = None,
) -> BundleFrameLocation:
    """Resolve one requested parent frame to an accepted segment and local index.

    Exactly one identifier must be supplied. Frames in the manifest's
    ``rejected_frames`` list and frames named by an emitted clip's
    ``bad_frame_indices`` are rejected with :class:`RejectedBundleFrameError`.
    Otherwise, the returned location identifies the owning NPZ, its zero-based
    local frame index, clip-local time, and parent-recording capture time.

    Args:
        manifest_path: Path to ``segments.json`` produced by positional
            conversion.
        frame_id: Exact value from an emitted archive's ``frame_ids``.
        source_frame_id: Exact value from ``source_frame_ids``.
        dataset_index: Zero-based source dataset position.
        selected_index: Zero-based position in the conversion's selected input
            frames.

    Raises:
        RejectedBundleFrameError: The requested frame was rejected by pose
            analysis or remains in a segment with a bad-frame diagnosis.
        BundleFrameNotFoundError: No record contains the requested identifier.
        ValueError: The query or manifest/NPZ contract is malformed or
            ambiguous.
    """

    query_field, query_value = _one_frame_query(
        frame_id=frame_id,
        source_frame_id=source_frame_id,
        dataset_index=dataset_index,
        selected_index=selected_index,
    )
    source_path = Path(manifest_path).resolve()
    manifest = _load_manifest(source_path)

    for record in manifest["rejected_frames"]:
        if _record_matches(record, query_field, query_value):
            raise RejectedBundleFrameError(
                f"requested frame was rejected: {record.get('reason', 'unspecified reason')}",
                query_field=query_field,
                query_value=query_value,
                details={
                    "rejection_source": "manifest_rejected_frame",
                    "manifest": str(source_path),
                    "rejected_frame": record,
                },
            )

    matches: list[BundleFrameLocation] = []
    for segment in manifest["segments"]:
        candidate = _resolve_in_segment(
            source_path,
            segment,
            query_field=query_field,
            query_value=query_value,
        )
        if candidate is not None:
            matches.append(candidate)

    if not matches:
        raise BundleFrameNotFoundError(
            "requested frame is absent from rejected records and emitted segments",
            query_field=query_field,
            query_value=query_value,
            details={"manifest": str(source_path)},
        )
    if len(matches) > 1:
        raise ValueError(
            f"{query_field}={query_value!r} is ambiguous across emitted segments"
        )
    return matches[0]


def _one_frame_query(**queries: str | int | None) -> tuple[str, str | int]:
    """Validate and normalize exactly one supported frame identifier."""

    supplied = [(name, value) for name, value in queries.items() if value is not None]
    if len(supplied) != 1:
        raise ValueError(
            "exactly one of frame_id, source_frame_id, dataset_index, or "
            "selected_index is required"
        )
    name, value = supplied[0]
    if name not in _QUERY_FIELDS:
        raise ValueError(f"unsupported frame query field {name!r}")
    if name.endswith("_index"):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return name, value
    normalized = str(value)
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    return name, normalized


def _load_manifest(path: Path) -> dict[str, Any]:
    """Load and minimally validate a segmented-pose manifest."""

    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("segmented pose manifest must contain a JSON object")
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(
            f"unsupported segmented pose manifest schema {payload.get('schema')!r}"
        )
    for field in ("segments", "rejected_frames"):
        if not isinstance(payload.get(field), list):
            raise ValueError(f"segmented pose manifest field {field!r} must be a list")
    return payload


def _record_matches(
    record: dict[str, Any],
    query_field: str,
    query_value: str | int,
) -> bool:
    """Return whether a manifest record matches an explicitly typed query."""

    if not isinstance(record, dict) or query_field not in record:
        return False
    value = record[query_field]
    if query_field.endswith("_index"):
        return isinstance(value, int) and not isinstance(value, bool) and value == query_value
    return str(value) == query_value


def _resolve_in_segment(
    manifest_path: Path,
    segment: dict[str, Any],
    *,
    query_field: str,
    query_value: str | int,
) -> BundleFrameLocation | None:
    """Resolve one query against a validated segment archive."""

    if not isinstance(segment, dict):
        raise ValueError("each segmented pose manifest segment must be an object")
    motion_path = _segment_motion_path(manifest_path, segment)
    validate_amass_smpl(motion_path)
    with np.load(motion_path, allow_pickle=False) as data:
        required = {
            "frame_ids",
            "source_frame_ids",
            "source_dataset_indices",
            "times",
            "source_capture_times",
            "bad_frame_indices",
            "bad_frame_ids",
            "bad_frame_reasons",
        }
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(
                f"bundle segment {motion_path} is missing fields: {missing}"
            )
        frame_ids = _string_frames(data["frame_ids"], "frame_ids")
        source_frame_ids = _string_frames(
            data["source_frame_ids"],
            "source_frame_ids",
        )
        dataset_indices = np.asarray(data["source_dataset_indices"])
        times = np.asarray(data["times"], dtype=np.float64)
        source_times = np.asarray(data["source_capture_times"], dtype=np.float64)
        frame_count = len(frame_ids)
        for name, values in (
            ("source_frame_ids", source_frame_ids),
            ("source_dataset_indices", dataset_indices),
            ("times", times),
            ("source_capture_times", source_times),
        ):
            if np.asarray(values).shape != (frame_count,):
                raise ValueError(
                    f"bundle segment {motion_path} field {name!r} must have "
                    f"shape ({frame_count},)"
                )

        local_matches = _segment_local_matches(
            segment,
            query_field=query_field,
            query_value=query_value,
            frame_ids=frame_ids,
            source_frame_ids=source_frame_ids,
            dataset_indices=dataset_indices,
        )
        if not local_matches:
            return None
        if len(local_matches) != 1:
            raise ValueError(
                f"{query_field}={query_value!r} occurs more than once in {motion_path}"
            )
        local_index = local_matches[0]
        bad_indices = np.asarray(data["bad_frame_indices"])
        bad_ids = _string_frames(data["bad_frame_ids"], "bad_frame_ids")
        bad_reasons = _string_frames(
            data["bad_frame_reasons"],
            "bad_frame_reasons",
        )
        if bad_indices.ndim != 1 or not np.issubdtype(bad_indices.dtype, np.integer):
            raise ValueError("bad_frame_indices must be a one-dimensional integer array")
        if len(bad_indices) != len(bad_ids) or len(bad_indices) != len(bad_reasons):
            raise ValueError(
                "bad_frame_indices, bad_frame_ids, and bad_frame_reasons must "
                "have the same length"
            )
        if np.any(bad_indices < 0) or np.any(bad_indices >= frame_count):
            raise ValueError("bad_frame_indices contains an out-of-range local index")
        if len(np.unique(bad_indices)) != len(bad_indices):
            raise ValueError("bad_frame_indices must not contain duplicates")
        expected_bad_ids = [frame_ids[int(index)] for index in bad_indices]
        if bad_ids != expected_bad_ids:
            raise ValueError("bad_frame_ids do not match bad_frame_indices")
        bad_positions = np.flatnonzero(bad_indices == local_index)
        if len(bad_positions):
            reason = bad_reasons[int(bad_positions[0])]
            raise RejectedBundleFrameError(
                f"requested frame is diagnosed as bad: {reason}",
                query_field=query_field,
                query_value=query_value,
                details={
                    "rejection_source": "segment_bad_frame",
                    "manifest": str(manifest_path),
                    "motion_path": str(motion_path),
                    "segment_id": str(segment.get("segment_id", "")),
                    "segment_index": int(segment["segment_index"]),
                    "local_index": local_index,
                },
            )

        selected_start = _required_nonnegative_int(segment, "selected_start_index")
        return BundleFrameLocation(
            manifest_path=manifest_path,
            motion_path=motion_path,
            segment_id=str(segment.get("segment_id", "")),
            segment_index=_required_nonnegative_int(segment, "segment_index"),
            local_index=local_index,
            selected_index=selected_start + local_index,
            dataset_index=int(dataset_indices[local_index]),
            frame_id=frame_ids[local_index],
            source_frame_id=source_frame_ids[local_index],
            clip_time_seconds=float(times[local_index]),
            source_capture_time_seconds=float(source_times[local_index]),
        )


def _segment_motion_path(manifest_path: Path, segment: dict[str, Any]) -> Path:
    """Resolve a manifest-relative NPZ while preventing path traversal."""

    raw_path = segment.get("output_path")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("each manifest segment requires a non-empty output_path")
    relative_path = Path(raw_path)
    if relative_path.is_absolute():
        raise ValueError("manifest segment output_path must be relative")
    sequence_dir = manifest_path.parent.resolve()
    motion_path = (sequence_dir / relative_path).resolve()
    if not motion_path.is_relative_to(sequence_dir):
        raise ValueError("manifest segment output_path escapes the sequence directory")
    return motion_path


def _segment_local_matches(
    segment: dict[str, Any],
    *,
    query_field: str,
    query_value: str | int,
    frame_ids: list[str],
    source_frame_ids: list[str],
    dataset_indices: np.ndarray,
) -> list[int]:
    """Return local indices matching one query within a segment."""

    if query_field == "selected_index":
        start = _required_nonnegative_int(segment, "selected_start_index")
        stop = _required_nonnegative_int(segment, "selected_stop_index_exclusive")
        if stop < start or stop - start != len(frame_ids):
            raise ValueError("manifest selected range does not match segment frame count")
        index = int(query_value) - start
        return [index] if 0 <= index < len(frame_ids) else []
    if query_field == "dataset_index":
        return [
            int(index)
            for index in np.flatnonzero(dataset_indices == int(query_value))
        ]
    values = frame_ids if query_field == "frame_id" else source_frame_ids
    return [index for index, value in enumerate(values) if value == query_value]


def _string_frames(values, name: str) -> list[str]:
    """Return a one-dimensional non-object string array as Python strings."""

    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in {"U", "S"}:
        raise ValueError(f"{name} must be a one-dimensional string array")
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in array.tolist()
    ]


def _required_nonnegative_int(record: dict[str, Any], field: str) -> int:
    """Read one required non-negative integer from a manifest record."""

    value = record.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"manifest segment field {field!r} must be non-negative integer")
    return value
