# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Validated AMASS-style base-SMPL NPZ serialization."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
from numpy.typing import ArrayLike

from .cmu.rotations import axis_angle_to_matrix, matrix_to_axis_angle


# AMASS/MoSh++ motion is stored in a right-handed world with +Z up, -Y
# forward, and +X pointing to the subject's left.  Source adapters and fitting
# profiles may use base SMPL's native Y-up/+Z-forward frame internally, but
# every archive written by this module is converted to this canonical frame.
AMASS_WORLD_UP_AXIS = "z"
AMASS_WORLD_FORWARD_AXIS = "-y"
AMASS_WORLD_AXES = (AMASS_WORLD_UP_AXIS, AMASS_WORLD_FORWARD_AXIS)

_Y_UP_TO_AMASS_WORLD = np.asarray(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


# These fields form this project's base-SMPL output contract. The last three
# make timing and world axes explicit instead of relying on consumer defaults.
REQUIRED_AMASS_SMPL_FIELDS = (
    "poses",
    "trans",
    "betas",
    "gender",
    "mocap_framerate",
    "times",
    "mocap_time_length",
    "world_up_axis",
    "world_forward_axis",
)

# Positional converters add this all-or-nothing extension so a zero-based
# AMASS clip can still be located in its unsplit camera or radar recording.
# Direct retargeters and third-party AMASS archives need not contain it.
SOURCE_TIMING_FIELDS = (
    "source_capture_times",
    "source_dataset_indices",
    "source_start_time_seconds",
    "source_start_dataset_index",
    "source_start_frame_id",
)


def write_amass_smpl(
    path: str | Path,
    *,
    poses: ArrayLike,
    trans: ArrayLike,
    betas: ArrayLike,
    gender: str,
    mocap_framerate: float,
    times: ArrayLike | None = None,
    world_up_axis: str = "y",
    world_forward_axis: str = "z",
    root_joint_offset: ArrayLike | None = None,
    **provenance,
) -> Path:
    """Write a deterministic, pickle-free AMASS-style base-SMPL archive.

    ``world_up_axis`` and ``world_forward_axis`` describe the input arrays.
    Their global root orientation and translation are converted to AMASS's
    canonical Z-up/-Y-forward world before serialization. Y-up input also
    requires the shaped SMPL pelvis offset because ``trans`` is applied after
    rotation about that joint. The archive uses base SMPL's 72-value pose
    layout and always contains the AMASS
    ``mocap_framerate`` field, explicit elapsed ``times`` in seconds, and
    ``mocap_time_length`` equal to ``T / mocap_framerate``. When ``times`` is
    omitted it is derived from the frame rate.
    """
    amass_poses, amass_trans, _ = convert_base_smpl_to_amass_world(
        poses,
        trans,
        world_up_axis=world_up_axis,
        world_forward_axis=world_forward_axis,
        root_joint_offset=root_joint_offset,
    )
    arrays = validated_amass_smpl_arrays(
        amass_poses,
        amass_trans,
        betas,
        gender,
        mocap_framerate,
        times=times,
        world_up_axis=AMASS_WORLD_UP_AXIS,
        world_forward_axis=AMASS_WORLD_FORWARD_AXIS,
    )
    # Provenance remains ordinary non-object NumPy arrays so every archive can
    # be opened safely with ``allow_pickle=False``.
    for key, value in provenance.items():
        if not key or key in arrays:
            raise ValueError(f"invalid or duplicate AMASS provenance field {key!r}")
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError(f"provenance field {key!r} would require pickle/object storage")
        if np.issubdtype(array.dtype, np.number) and not np.all(np.isfinite(array)):
            raise ValueError(f"provenance field {key!r} contains non-finite values")
        if key == "coordinate_transform":
            # A coordinate change may rotate axes but must not scale or mirror
            # the reconstructed body.
            if array.shape != (3, 3) or not np.allclose(array.T @ array, np.eye(3), atol=1e-7):
                raise ValueError("coordinate_transform must be an orthogonal 3x3 matrix")
            if not np.isclose(np.linalg.det(array), 1.0, atol=1e-7):
                raise ValueError("coordinate_transform must not contain a reflection")
        arrays[key] = array
    output_path = _normalized_npz_path(path)
    _atomic_savez_compressed(output_path, arrays)
    # Reopen the serialized file rather than assuming the in-memory validation
    # guarantees the on-disk representation and dtypes.
    validate_amass_smpl(output_path)
    return output_path


def validate_amass_smpl(path: str | Path) -> dict[str, object]:
    """Load with ``allow_pickle=False`` and validate the base-SMPL contract."""
    with np.load(path, allow_pickle=False) as data:
        missing = [field for field in REQUIRED_AMASS_SMPL_FIELDS if field not in data]
        if missing:
            raise ValueError(f"AMASS-style archive is missing fields: {missing}")
        _validate_stored_core_arrays(data)
        stored_up_axis = _scalar_string(data["world_up_axis"], "world_up_axis")
        stored_forward_axis = _scalar_string(
            data["world_forward_axis"],
            "world_forward_axis",
        )
        if (stored_up_axis.lower(), stored_forward_axis.lower()) != AMASS_WORLD_AXES:
            raise ValueError(
                "converted AMASS-style archives must use world_up_axis='z' "
                "and world_forward_axis='-y'"
            )
        arrays = validated_amass_smpl_arrays(
            data["poses"],
            data["trans"],
            data["betas"],
            _scalar_string(data["gender"], "gender"),
            float(np.asarray(data["mocap_framerate"]).item()),
            times=data["times"],
            world_up_axis=stored_up_axis,
            world_forward_axis=stored_forward_axis,
        )
        stored_time_length = np.asarray(data["mocap_time_length"])
        if stored_time_length.shape != ():
            raise ValueError("mocap_time_length must be a scalar")
        if not np.isclose(
            float(stored_time_length.item()),
            float(arrays["mocap_time_length"].item()),
            rtol=1e-6,
            atol=1e-9,
        ):
            raise ValueError("mocap_time_length must equal frame_count / mocap_framerate")
        source_timing = _validate_optional_source_timing(
            data,
            frame_count=int(arrays["poses"].shape[0]),
        )
        # Apply the pickle and finiteness rules to optional provenance as well
        # as to the required core fields.
        for name in data.files:
            value = np.asarray(data[name])
            if value.dtype.hasobject:
                raise ValueError(f"AMASS-style field {name!r} requires pickle/object storage")
            if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
                raise ValueError(f"AMASS-style field {name!r} contains non-finite values")
        summary: dict[str, object] = {
            "frames": int(arrays["poses"].shape[0]),
            "pose_dimension": int(arrays["poses"].shape[1]),
            "gender": str(np.asarray(arrays["gender"]).item()),
            "mocap_framerate": float(np.asarray(arrays["mocap_framerate"]).item()),
            "duration_seconds": float(arrays["mocap_time_length"].item()),
            "last_timestamp_seconds": float(arrays["times"][-1]),
            "world_up_axis": str(arrays["world_up_axis"].item()),
            "world_forward_axis": str(arrays["world_forward_axis"].item()),
            "source_timing_present": bool(source_timing),
            "fields": sorted(data.files),
        }
        summary.update(source_timing)
        return summary


def _validate_optional_source_timing(
    data,
    *,
    frame_count: int,
) -> dict[str, object]:
    """Validate and summarize the parent-recording timing extension, if any."""

    expected = set(SOURCE_TIMING_FIELDS)
    present = expected.intersection(data.files)
    if not present:
        return {}
    if present != expected:
        missing = sorted(expected - present)
        raise ValueError(
            "source timing extension is incomplete; missing fields: "
            f"{missing}"
        )

    capture_times = np.asarray(data["source_capture_times"])
    if capture_times.shape != (frame_count,) or capture_times.dtype != np.dtype(
        np.float64
    ):
        raise ValueError(
            "source_capture_times must use float64 dtype and have shape "
            f"({frame_count},)"
        )
    if np.any(capture_times < 0.0) or (
        frame_count > 1 and np.any(np.diff(capture_times) <= 0.0)
    ):
        raise ValueError(
            "source_capture_times must be non-negative and strictly increasing"
        )

    dataset_indices = np.asarray(data["source_dataset_indices"])
    if dataset_indices.shape != (frame_count,) or dataset_indices.dtype != np.dtype(
        np.int64
    ):
        raise ValueError(
            "source_dataset_indices must use int64 dtype and have shape "
            f"({frame_count},)"
        )
    if np.any(dataset_indices < 0) or (
        frame_count > 1 and np.any(np.diff(dataset_indices) <= 0)
    ):
        raise ValueError(
            "source_dataset_indices must be non-negative and strictly increasing"
        )

    start_time = np.asarray(data["source_start_time_seconds"])
    if start_time.shape != () or start_time.dtype != np.dtype(np.float64):
        raise ValueError("source_start_time_seconds must be a float64 scalar")
    if not np.isclose(float(start_time.item()), float(capture_times[0])):
        raise ValueError(
            "source_start_time_seconds must equal source_capture_times[0]"
        )

    start_index = np.asarray(data["source_start_dataset_index"])
    if start_index.shape != () or start_index.dtype != np.dtype(np.int64):
        raise ValueError("source_start_dataset_index must be an int64 scalar")
    if int(start_index.item()) != int(dataset_indices[0]):
        raise ValueError(
            "source_start_dataset_index must equal source_dataset_indices[0]"
        )

    start_frame_id = _scalar_string(
        data["source_start_frame_id"],
        "source_start_frame_id",
    )
    if not start_frame_id:
        raise ValueError("source_start_frame_id must not be empty")

    return {
        "source_start_time_seconds": float(capture_times[0]),
        "source_end_time_seconds": float(capture_times[-1]),
        "source_start_dataset_index": int(dataset_indices[0]),
        "source_end_dataset_index": int(dataset_indices[-1]),
        "source_start_frame_id": start_frame_id,
    }


def validated_amass_smpl_arrays(
    poses,
    trans,
    betas,
    gender: str,
    mocap_framerate: float,
    *,
    times: ArrayLike | None = None,
    world_up_axis: str = "y",
    world_forward_axis: str = "z",
) -> dict[str, np.ndarray]:
    """Validate and normalize the common base-SMPL AMASS fields."""

    # Normalize numerics once so both writers and readers enforce identical
    # shapes, precision, and finiteness rules.
    pose_values = np.asarray(poses, dtype=np.float64)
    translations = np.asarray(trans, dtype=np.float64)
    beta_values = np.asarray(betas, dtype=np.float64).reshape(-1)
    normalized_gender = str(gender).lower()
    fps = float(mocap_framerate)
    normalized_up, normalized_forward = _validated_world_axes(
        world_up_axis,
        world_forward_axis,
    )
    if pose_values.ndim != 2 or pose_values.shape[1] != 72:
        raise ValueError("base-SMPL poses must have shape (T, 72)")
    if pose_values.shape[0] == 0:
        raise ValueError("base-SMPL sequence must contain at least one frame")
    if translations.shape != (pose_values.shape[0], 3):
        raise ValueError("trans must have shape (T, 3) with the same T as poses")
    if beta_values.shape != (10,):
        raise ValueError("base-SMPL betas must have shape (10,)")
    if normalized_gender not in {"neutral", "male", "female"}:
        raise ValueError("gender must be neutral, male, or female")
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("mocap_framerate must be positive")
    if not np.all(np.isfinite(pose_values)) or not np.all(np.isfinite(translations)):
        raise ValueError("poses/trans contain non-finite values")
    if not np.all(np.isfinite(beta_values)):
        raise ValueError("betas contain non-finite values")

    # Explicit timestamps are accepted only when they describe the same uniform
    # cadence as mocap_framerate; irregular sampling cannot be encoded honestly
    # by a single AMASS frame-rate scalar.
    if times is None:
        time_values = np.arange(pose_values.shape[0], dtype=np.float64) / fps
    else:
        raw_times = np.asarray(times)
        if raw_times.dtype.kind not in {"i", "u", "f"}:
            raise ValueError("times must be a numeric array")
        time_values = np.asarray(raw_times, dtype=np.float64)
    if time_values.shape != (pose_values.shape[0],):
        raise ValueError(f"times must have shape ({pose_values.shape[0]},)")
    if not np.all(np.isfinite(time_values)):
        raise ValueError("times contain non-finite values")
    if not np.isclose(time_values[0], 0.0, atol=1e-9):
        raise ValueError("times must start at zero seconds")
    if len(time_values) > 1:
        deltas = np.diff(time_values)
        if np.any(deltas <= 0.0):
            raise ValueError("times must be strictly increasing")
        expected_delta = 1.0 / fps
        if not np.allclose(deltas, expected_delta, rtol=1e-6, atol=1e-9):
            raise ValueError("times must have uniform spacing consistent with mocap_framerate")
    return {
        "poses": pose_values,
        "trans": translations,
        "betas": beta_values,
        "gender": np.asarray(normalized_gender),
        "mocap_framerate": np.asarray(fps, dtype=np.float64),
        "times": time_values,
        # Match the AMASS/MoSh++ clip-length convention, which includes the
        # final frame's sampling interval and is therefore T / fps.
        "mocap_time_length": np.asarray(pose_values.shape[0] / fps, dtype=np.float64),
        "world_up_axis": np.asarray(normalized_up),
        "world_forward_axis": np.asarray(normalized_forward),
    }


def convert_base_smpl_to_amass_world(
    poses: ArrayLike,
    trans: ArrayLike,
    *,
    world_up_axis: str,
    world_forward_axis: str,
    root_joint_offset: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert base-SMPL root motion into canonical AMASS world coordinates.

    Args:
        poses: Base-SMPL axis-angle poses shaped ``(T, 72)``.
        trans: Global translations shaped ``(T, 3)``.
        world_up_axis: Up axis currently used by ``poses`` and ``trans``.
        world_forward_axis: Forward axis currently used by the inputs.
        root_joint_offset: Shaped base-SMPL pelvis position at zero
            translation. Required when converting Y-up input so the generated
            surface is rotated about the world origin rather than displaced by
            SMPL's internal rotation pivot.

    Returns:
        Converted poses, converted translations, and the applied 3x3 active
        world rotation. Body-relative joint rotations are unchanged.

    Raises:
        ValueError: If shapes, finiteness, or the input axes are invalid.
    """

    pose_values = np.asarray(poses, dtype=np.float64)
    translations = np.asarray(trans, dtype=np.float64)
    if pose_values.ndim != 2 or pose_values.shape[1] != 72:
        raise ValueError("base-SMPL poses must have shape (T, 72)")
    if translations.shape != (pose_values.shape[0], 3):
        raise ValueError("trans must have shape (T, 3) with the same T as poses")
    if not np.all(np.isfinite(pose_values)) or not np.all(np.isfinite(translations)):
        raise ValueError("poses/trans contain non-finite values")

    source_axes = _validated_world_axes(world_up_axis, world_forward_axis)
    if source_axes == AMASS_WORLD_AXES:
        return pose_values.copy(), translations.copy(), np.eye(3, dtype=np.float64)

    if root_joint_offset is None:
        raise ValueError(
            "root_joint_offset is required when converting Y-up base-SMPL motion"
        )
    pelvis_offset = np.asarray(root_joint_offset, dtype=np.float64)
    if pelvis_offset.shape != (3,) or not np.all(np.isfinite(pelvis_offset)):
        raise ValueError("root_joint_offset must contain three finite values")

    world_rotation = _Y_UP_TO_AMASS_WORLD
    converted_poses = pose_values.copy()
    root_rotations = axis_angle_to_matrix(pose_values[:, :3])
    converted_poses[:, :3] = matrix_to_axis_angle(world_rotation @ root_rotations)
    # smplx evaluates a vertex as R @ (v - J0) + J0 + trans.  Pre-multiplying
    # the root by C therefore needs C@trans + (C-I)@J0 to make the new surface
    # exactly C times the old surface.
    converted_trans = np.einsum("ij,tj->ti", world_rotation, translations)
    converted_trans += world_rotation @ pelvis_offset - pelvis_offset
    return converted_poses, converted_trans, world_rotation.copy()


def rotate_world_vectors_to_amass(
    values: ArrayLike,
    world_rotation: ArrayLike,
) -> np.ndarray:
    """Apply a serializer world rotation to points or vectors ending in XYZ."""

    vectors = np.asarray(values, dtype=np.float64)
    rotation = np.asarray(world_rotation, dtype=np.float64)
    if vectors.shape[-1:] != (3,):
        raise ValueError("world vectors must end in dimension 3")
    if rotation.shape != (3, 3):
        raise ValueError("world_rotation must have shape (3, 3)")
    if not np.all(np.isfinite(vectors)) or not np.all(np.isfinite(rotation)):
        raise ValueError("world vectors/rotation contain non-finite values")
    return np.einsum("ij,...j->...i", rotation, vectors)


def _validated_world_axes(world_up_axis: str, world_forward_axis: str) -> tuple[str, str]:
    up = str(world_up_axis).strip().lower()
    forward = str(world_forward_axis).strip().lower()
    # Both supported frames are right-handed with +X pointing subject-left.
    if (up, forward) not in {("y", "z"), ("z", "-y")}:
        raise ValueError(
            "world axes must be right-handed x-left/y-up/+z-forward or "
            "x-left/z-up/-y-forward"
        )
    return up, forward


def _validate_stored_core_arrays(data) -> None:
    """Enforce the serialized contract before any numeric normalization."""

    poses = np.asarray(data["poses"])
    if poses.ndim != 2 or poses.shape[1] != 72 or poses.shape[0] == 0:
        raise ValueError("stored poses must have shape (T, 72) with T > 0")
    frame_count = int(poses.shape[0])
    expected_shapes = {
        "poses": (frame_count, 72),
        "trans": (frame_count, 3),
        "betas": (10,),
        "times": (frame_count,),
        "mocap_framerate": (),
        "mocap_time_length": (),
    }
    for name, expected_shape in expected_shapes.items():
        value = np.asarray(data[name])
        if value.shape != expected_shape:
            raise ValueError(f"stored {name} must have shape {expected_shape}")
        if value.dtype != np.dtype(np.float64):
            raise ValueError(f"stored {name} must use float64 dtype")
    gender = np.asarray(data["gender"])
    if gender.shape != () or gender.dtype.kind not in {"U", "S"}:
        raise ValueError("stored gender must be a scalar string")
    _scalar_string(data["world_up_axis"], "world_up_axis")
    _scalar_string(data["world_forward_axis"], "world_forward_axis")


def _scalar_string(value, name: str) -> str:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in {"U", "S"}:
        raise ValueError(f"stored {name} must be a scalar string")
    scalar = array.item()
    return scalar.decode("utf-8") if isinstance(scalar, bytes) else str(scalar)


def _normalized_npz_path(path: str | Path) -> Path:
    output_path = Path(path)
    if output_path.suffix != ".npz":
        raise ValueError("AMASS-style output path must end in .npz")
    return output_path


def _atomic_savez_compressed(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Atomically replace ``path`` after a complete compressed write."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        # Replacement occurs only after the compressed archive reaches durable
        # storage, so a failed write cannot corrupt a previous result.
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
