# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Shared pose fitting helpers and result serialization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import __version__
from .amass_io import (
    AMASS_WORLD_FORWARD_AXIS,
    AMASS_WORLD_UP_AXIS,
    _atomic_savez_compressed,
    _scalar_string,
    convert_base_smpl_to_amass_world,
    rotate_world_vectors_to_amass,
    validate_amass_smpl,
    validated_amass_smpl_arrays,
)
from .geometry import smooth_points

# Generic pose objective multipliers. Dataset-specific target weights and
# vector terms live in YAML profiles; these defaults balance the shared losses.
DEFAULT_POSE_WEIGHTS: dict[str, float] = {
    "keypoint": 1.0,
    "latent": 0.00001,
    "root_facing": 1.0,
    "trans_smooth": 0.2,
    "root_smooth": 0.002,
    "latent_smooth": 0.005,
    "joint_accel": 0.03,
    "fixed_joint": 0.001,
    "vector_alignment": 0.002,
}


@dataclass(frozen=True)
class PoseFitResult:
    """Fitted SMPL motion plus source provenance and quality diagnostics.

    ``frame_ids`` index every emitted pose in output order. Bad-frame records
    preserve their source-facing IDs; :attr:`bad_frame_indices` resolves the
    matching zero-based output positions without storing redundant mutable
    state in memory.
    """

    poses: NDArray[np.float64]
    trans: NDArray[np.float64]
    betas: NDArray[np.float64]
    gender: str
    frame_ids: NDArray[np.str_]
    source_frame_ids: NDArray[np.str_]
    target_joints: NDArray[np.float64]
    fitted_joints: NDArray[np.float64]
    facing: NDArray[np.float64]
    root_facing_dot: NDArray[np.float64]
    vposer_prior_energy: NDArray[np.float64]
    vposer_prior_logprob: NDArray[np.float64]
    per_joint_errors: NDArray[np.float64]
    bad_frame_ids: NDArray[np.str_]
    bad_frame_reasons: NDArray[np.str_]
    dropped_frame_ids: NDArray[np.str_]
    dropped_frame_reasons: NDArray[np.str_]
    fit_metrics: dict[str, float]
    profile: str | None = None
    source_joint_names: NDArray[np.str_] | None = None
    target_joint_names: NDArray[np.str_] | None = None
    source_sequence_id: str | None = None
    subject_id: str | None = None
    times: NDArray[np.float64] | None = None
    mocap_framerate: float | None = None
    # ``times`` is necessarily zero-based within each AMASS clip. These arrays
    # preserve the clip's positions in its unsplit source recording so a
    # segmented result can still be synchronized with camera/radar streams.
    source_capture_times: NDArray[np.float64] | None = None
    source_dataset_indices: NDArray[np.int64] | None = None
    world_up_axis: str = "y"
    world_forward_axis: str = "z"
    root_joint_offset: NDArray[np.float64] | None = None

    @property
    def bad_frame_indices(self) -> NDArray[np.int64]:
        """Return zero-based output positions for all diagnosed frames."""

        frame_ids = np.asarray(self.frame_ids).astype(str)
        bad_frame_ids = np.asarray(self.bad_frame_ids).astype(str)
        return _diagnostic_frame_indices(frame_ids, bad_frame_ids)


def load_shape_npz(path: str | Path) -> tuple[NDArray[np.float64], str]:
    """Load betas and gender from a Stage-1 shape artifact."""
    with np.load(path, allow_pickle=False) as data:
        missing = [name for name in ("betas", "gender") if name not in data]
        if missing:
            raise ValueError(f"shape archive is missing fields: {missing}")
        betas = np.asarray(data["betas"], dtype=np.float64).reshape(-1)
        gender = str(np.asarray(data["gender"]).item()).lower()
    if betas.shape != (10,) or not np.all(np.isfinite(betas)):
        raise ValueError("shape archive betas must contain ten finite coefficients")
    if gender not in {"neutral", "male", "female"}:
        raise ValueError("shape archive gender must be neutral, male, or female")
    return betas, gender


def load_pose_result_npz(path: str | Path) -> PoseFitResult:
    """Load a saved Stage-4 pose artifact for diagnostics/visualization.

    Current archives are validated against the timed AMASS-style contract.
    Legacy archives without timing remain readable so they can be migrated, but
    cannot be saved again until a frame rate is supplied.
    """

    source_path = Path(path)
    # Probe timing separately so partially timed archives are rejected before a
    # legacy fallback could hide missing AMASS fields.
    with np.load(source_path, allow_pickle=False) as probe:
        timing_fields = {"times", "mocap_framerate", "mocap_time_length"}
        present_timing = timing_fields.intersection(probe.files)
        if present_timing and present_timing != timing_fields:
            missing_timing = sorted(timing_fields - present_timing)
            raise ValueError(f"timed pose archive is missing fields: {missing_timing}")
        is_timed_archive = present_timing == timing_fields
        source_provenance_fields = {
            "source_capture_times",
            "source_dataset_indices",
            "source_start_time_seconds",
            "source_start_dataset_index",
            "source_start_frame_id",
        }
        present_provenance = source_provenance_fields.intersection(probe.files)
        if present_provenance and present_provenance != source_provenance_fields:
            missing_provenance = sorted(source_provenance_fields - present_provenance)
            raise ValueError(
                "segmented pose archive is missing source provenance fields: "
                f"{missing_provenance}"
            )
    if is_timed_archive:
        validate_amass_smpl(source_path)

    with np.load(source_path, allow_pickle=False) as data:
        required = (
            "poses",
            "trans",
            "betas",
            "gender",
            "target_joints",
            "fitted_joints",
            "root_facing_dot",
            "per_joint_errors",
            "fit_metrics",
        )
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"pose archive is missing fields: {missing}")
        poses = np.asarray(data["poses"], dtype=np.float64)
        trans = np.asarray(data["trans"], dtype=np.float64)
        betas = np.asarray(data["betas"], dtype=np.float64)
        gender = str(np.asarray(data["gender"]).item()).lower()
        times = np.asarray(data["times"], dtype=np.float64) if "times" in data else None
        mocap_framerate = (
            float(np.asarray(data["mocap_framerate"]).item())
            if "mocap_framerate" in data
            else None
        )
        # Legacy archives are normalized with a temporary 1 Hz cadence only to
        # validate pose/shape arrays; timing remains ``None`` in the result.
        if mocap_framerate is None:
            core = validated_amass_smpl_arrays(
                poses,
                trans,
                betas,
                gender,
                1.0,
                world_up_axis=(
                    _scalar_string(data["world_up_axis"], "world_up_axis")
                    if "world_up_axis" in data
                    else "y"
                ),
                world_forward_axis=(
                    _scalar_string(data["world_forward_axis"], "world_forward_axis")
                    if "world_forward_axis" in data
                    else "z"
                ),
            )
        else:
            core = validated_amass_smpl_arrays(
                poses,
                trans,
                betas,
                gender,
                mocap_framerate,
                times=times,
                world_up_axis=_scalar_string(data["world_up_axis"], "world_up_axis"),
                world_forward_axis=_scalar_string(
                    data["world_forward_axis"],
                    "world_forward_axis",
                ),
            )
            times = core["times"]
        num_frames = int(core["poses"].shape[0])
        # Older artifacts did not store facing explicitly, but it is exactly the
        # root rotation's +Z column and can be recovered without approximation.
        facing = (
            np.asarray(data["facing"], dtype=np.float64)
            if "facing" in data
            else _facing_from_poses(core["poses"])
        )
        frame_ids = _load_frame_string_array(data, "frame_ids", "source_frame_ids")
        bad_frame_ids = _load_frame_string_array(
            data,
            "bad_frame_ids",
            "dropped_frame_ids",
        )
        expected_bad_indices = _diagnostic_frame_indices(
            frame_ids.astype(str),
            bad_frame_ids.astype(str),
        )
        if "bad_frame_indices" in data:
            stored_bad_indices = np.asarray(data["bad_frame_indices"])
            if (
                stored_bad_indices.ndim != 1
                or not np.issubdtype(stored_bad_indices.dtype, np.integer)
                or not np.array_equal(stored_bad_indices, expected_bad_indices)
            ):
                raise ValueError(
                    "bad_frame_indices must match bad_frame_ids positions in frame_ids"
                )
        result = PoseFitResult(
            poses=core["poses"],
            trans=core["trans"],
            betas=core["betas"],
            gender=str(np.asarray(core["gender"]).item()),
            frame_ids=frame_ids,
            source_frame_ids=_load_source_frame_ids(data),
            target_joints=np.asarray(data["target_joints"], dtype=np.float64),
            fitted_joints=np.asarray(data["fitted_joints"], dtype=np.float64),
            facing=facing,
            root_facing_dot=np.asarray(data["root_facing_dot"], dtype=np.float64),
            vposer_prior_energy=(
                np.asarray(data["vposer_prior_energy"], dtype=np.float64)
                if "vposer_prior_energy" in data
                else np.full(num_frames, np.nan, dtype=np.float64)
            ),
            vposer_prior_logprob=(
                np.asarray(data["vposer_prior_logprob"], dtype=np.float64)
                if "vposer_prior_logprob" in data
                else np.full(num_frames, np.nan, dtype=np.float64)
            ),
            per_joint_errors=np.asarray(data["per_joint_errors"], dtype=np.float64),
            bad_frame_ids=bad_frame_ids,
            bad_frame_reasons=_load_frame_string_array(data, "bad_frame_reasons", "dropped_frame_reasons"),
            dropped_frame_ids=_load_frame_string_array(data, "dropped_frame_ids"),
            dropped_frame_reasons=_load_frame_string_array(data, "dropped_frame_reasons"),
            fit_metrics=json.loads(str(np.asarray(data["fit_metrics"]).item())),
            profile=str(np.asarray(data["profile"]).item()) if "profile" in data else None,
            source_joint_names=np.asarray(data["source_joint_names"]) if "source_joint_names" in data else None,
            target_joint_names=np.asarray(data["target_joint_names"]) if "target_joint_names" in data else None,
            source_sequence_id=str(np.asarray(data["source_sequence_id"]).item()) if "source_sequence_id" in data else None,
            subject_id=str(np.asarray(data["subject_id"]).item()) if "subject_id" in data else None,
            times=times,
            mocap_framerate=mocap_framerate,
            source_capture_times=(
                np.asarray(data["source_capture_times"], dtype=np.float64)
                if "source_capture_times" in data
                else None
            ),
            source_dataset_indices=(
                np.asarray(data["source_dataset_indices"])
                if "source_dataset_indices" in data
                else None
            ),
            world_up_axis=str(np.asarray(core["world_up_axis"]).item()),
            world_forward_axis=str(np.asarray(core["world_forward_axis"]).item()),
            root_joint_offset=(
                np.asarray(data["smpl_root_joint_offset"], dtype=np.float64)
                if "smpl_root_joint_offset" in data
                else None
            ),
        )
        provenance = _validated_source_provenance(result, frame_count=num_frames)
        if provenance:
            for name in (
                "source_start_time_seconds",
                "source_start_dataset_index",
                "source_start_frame_id",
            ):
                stored = np.asarray(data[name])
                expected = np.asarray(provenance[name])
                if stored.shape != expected.shape or not np.array_equal(stored, expected):
                    raise ValueError(f"{name} must match the first source frame")
        return result


def save_pose_result(result: PoseFitResult, output_path: str | Path) -> None:
    """Save a timed Stage-4 archive in canonical AMASS world coordinates."""
    path = Path(output_path)
    if path.suffix != ".npz":
        raise ValueError("pose output path must end in .npz")
    times, mocap_framerate = _validated_pose_timing(result)
    amass_poses, amass_trans, world_rotation = convert_base_smpl_to_amass_world(
        result.poses,
        result.trans,
        world_up_axis=result.world_up_axis,
        world_forward_axis=result.world_forward_axis,
        root_joint_offset=result.root_joint_offset,
    )
    arrays = validated_amass_smpl_arrays(
        amass_poses,
        amass_trans,
        result.betas,
        result.gender,
        mocap_framerate,
        times=times,
        world_up_axis=AMASS_WORLD_UP_AXIS,
        world_forward_axis=AMASS_WORLD_FORWARD_AXIS,
    )
    # Scientific diagnostics are part of the persisted artifact and receive the
    # same shape/finiteness scrutiny as the AMASS core arrays.
    diagnostics = _validated_pose_diagnostics(result, frame_count=len(arrays["poses"]))
    for field in ("target_joints", "fitted_joints", "facing"):
        diagnostics[field] = rotate_world_vectors_to_amass(
            diagnostics[field],
            world_rotation,
        )
    arrays.update(diagnostics)
    arrays.update(
        _validated_source_provenance(result, frame_count=len(arrays["poses"]))
    )
    arrays.update(
        {
            "output_format": np.asarray("amass_style_base_smpl_72"),
            "surface_model_type": np.asarray("smpl"),
            "sparse_smpl_fit_version": np.asarray(__version__),
            "profile": np.asarray(result.profile or ""),
            "source_sequence_id": np.asarray(result.source_sequence_id or ""),
            "subject_id": np.asarray(result.subject_id or ""),
        }
    )
    if result.root_joint_offset is not None:
        root_joint_offset = np.asarray(result.root_joint_offset, dtype=np.float64)
        if root_joint_offset.shape != (3,) or not np.all(np.isfinite(root_joint_offset)):
            raise ValueError("PoseFitResult.root_joint_offset must contain three finite values")
        arrays["smpl_root_joint_offset"] = root_joint_offset
    # Validate the reopened archive before publishing the JSON sidecar, ensuring
    # a sidecar never accompanies a malformed motion file.
    _atomic_savez_compressed(path, arrays)
    validate_amass_smpl(path)
    save_bad_frame_diagnosis(result, path.with_name("bad_frames.json"))


def _validated_pose_timing(
    result: PoseFitResult,
) -> tuple[NDArray[np.float64], float]:
    """Return the self-contained timing contract for a saved pose sequence."""

    poses = np.asarray(result.poses)
    if poses.ndim != 2:
        raise ValueError("PoseFitResult.poses must be a two-dimensional array")
    frame_count = int(poses.shape[0])
    if result.mocap_framerate is None:
        raise ValueError(
            "PoseFitResult.mocap_framerate is required; set dataset.frame_rate "
            "in the YAML profile"
        )
    mocap_framerate = float(result.mocap_framerate)
    if not np.isfinite(mocap_framerate) or mocap_framerate <= 0.0:
        raise ValueError("PoseFitResult.mocap_framerate must be positive and finite")

    # Delegate cadence validation to the same function used by public AMASS
    # serialization so Stage-4 outputs cannot develop a parallel timing policy.
    core = validated_amass_smpl_arrays(
        result.poses,
        result.trans,
        result.betas,
        result.gender,
        mocap_framerate,
        times=result.times,
    )
    return core["times"], mocap_framerate


def _validated_pose_diagnostics(
    result: PoseFitResult,
    *,
    frame_count: int,
) -> dict[str, np.ndarray]:
    """Validate diagnostic arrays before they enter a scientific artifact."""

    target_joints = _finite_array(
        result.target_joints,
        "target_joints",
        ndim=3,
    )
    if target_joints.shape[0] != frame_count or target_joints.shape[2] != 3:
        raise ValueError("target_joints must have shape (T, K, 3)")
    target_count = int(target_joints.shape[1])
    fitted_joints = _finite_array(result.fitted_joints, "fitted_joints", ndim=3)
    if fitted_joints.shape != target_joints.shape:
        raise ValueError("fitted_joints must have the same shape as target_joints")

    # All frame-indexed diagnostics must share T; per-joint error additionally
    # shares K with target and fitted sparse joints.
    expected_by_name = {
        "facing": (frame_count, 3),
        "root_facing_dot": (frame_count,),
        "vposer_prior_energy": (frame_count,),
        "vposer_prior_logprob": (frame_count,),
        "per_joint_errors": (frame_count, target_count),
    }
    numeric = {
        name: _finite_array(getattr(result, name), name, shape=shape)
        for name, shape in expected_by_name.items()
    }

    frame_ids = _string_vector(result.frame_ids, "frame_ids", length=frame_count)
    source_frame_ids = _string_vector(
        result.source_frame_ids,
        "source_frame_ids",
        length=frame_count,
    )
    bad_frame_ids = _string_vector(result.bad_frame_ids, "bad_frame_ids")
    bad_frame_reasons = _string_vector(result.bad_frame_reasons, "bad_frame_reasons")
    if len(bad_frame_ids) != len(bad_frame_reasons):
        raise ValueError("bad_frame_ids and bad_frame_reasons must have the same length")
    bad_frame_indices = _diagnostic_frame_indices(frame_ids, bad_frame_ids)
    dropped_frame_ids = _string_vector(result.dropped_frame_ids, "dropped_frame_ids")
    dropped_frame_reasons = _string_vector(result.dropped_frame_reasons, "dropped_frame_reasons")
    if len(dropped_frame_ids) != len(dropped_frame_reasons):
        raise ValueError("dropped_frame_ids and dropped_frame_reasons must have the same length")

    target_joint_names = _string_vector(
        _pose_joint_names(result),
        "target_joint_names",
        length=target_count,
    )
    source_joint_names = _string_vector(
        _source_joint_names(result),
        "source_joint_names",
    )
    # JSON-in-a-string-array keeps named scalar metrics self-describing without
    # introducing object dtype or pickle requirements.
    try:
        fit_metrics = json.dumps(result.fit_metrics, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("fit_metrics must be JSON-serializable and contain no NaN/Infinity") from exc

    return {
        "frame_ids": frame_ids,
        "source_frame_ids": source_frame_ids,
        "fit_metrics": np.asarray(fit_metrics),
        "target_joints": target_joints,
        "fitted_joints": fitted_joints,
        **numeric,
        "bad_frame_ids": bad_frame_ids,
        "bad_frame_indices": bad_frame_indices,
        "bad_frame_reasons": bad_frame_reasons,
        "dropped_frame_ids": dropped_frame_ids,
        "dropped_frame_reasons": dropped_frame_reasons,
        "joint_names": target_joint_names,
        "source_joint_names": source_joint_names,
        "target_joint_names": target_joint_names,
    }


def _validated_source_provenance(
    result: PoseFitResult,
    *,
    frame_count: int,
) -> dict[str, np.ndarray]:
    """Validate and serialize a clip's positions in its parent recording."""

    if result.source_capture_times is None and result.source_dataset_indices is None:
        return {}
    if result.source_capture_times is None or result.source_dataset_indices is None:
        raise ValueError(
            "source_capture_times and source_dataset_indices must be provided together"
        )

    capture_times = _finite_array(
        result.source_capture_times,
        "source_capture_times",
        shape=(frame_count,),
    )
    if np.any(capture_times < 0.0) or (
        frame_count > 1 and np.any(np.diff(capture_times) <= 0.0)
    ):
        raise ValueError(
            "source_capture_times must be non-negative and strictly increasing"
        )

    raw_indices = np.asarray(result.source_dataset_indices)
    if raw_indices.ndim != 1 or raw_indices.shape != (frame_count,):
        raise ValueError(
            f"source_dataset_indices must have shape ({frame_count},)"
        )
    if not np.issubdtype(raw_indices.dtype, np.integer):
        raise ValueError("source_dataset_indices must contain integers")
    dataset_indices = raw_indices.astype(np.int64, copy=False)
    if np.any(dataset_indices < 0) or (
        frame_count > 1 and np.any(np.diff(dataset_indices) <= 0)
    ):
        raise ValueError(
            "source_dataset_indices must be non-negative and strictly increasing"
        )

    frame_ids = _string_vector(result.frame_ids, "frame_ids", length=frame_count)
    source_frame_ids = _string_vector(
        result.source_frame_ids,
        "source_frame_ids",
        length=frame_count,
    )
    start_frame_id = source_frame_ids[0] or frame_ids[0]
    return {
        "source_capture_times": capture_times,
        "source_dataset_indices": dataset_indices,
        "source_start_time_seconds": np.asarray(capture_times[0]),
        "source_start_dataset_index": np.asarray(dataset_indices[0]),
        "source_start_frame_id": np.asarray(start_frame_id),
    }


def _finite_array(
    values,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _string_vector(values, name: str, *, length: int | None = None) -> NDArray[np.str_]:
    array = np.asarray(values).astype(str)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if length is not None and len(array) != length:
        raise ValueError(f"{name} must contain {length} values")
    return array


def _diagnostic_frame_indices(
    frame_ids: NDArray[np.str_],
    diagnostic_ids: NDArray[np.str_],
) -> NDArray[np.int64]:
    """Resolve zero-based output positions for source-facing diagnostic IDs."""

    if len(set(frame_ids.tolist())) != len(frame_ids):
        raise ValueError("frame_ids must be unique to record diagnostic indices")
    index_by_id = {str(frame_id): index for index, frame_id in enumerate(frame_ids)}
    unknown = sorted(set(diagnostic_ids.tolist()) - set(index_by_id))
    if unknown:
        raise ValueError(f"bad_frame_ids contains IDs absent from frame_ids: {unknown}")
    return np.asarray(
        [index_by_id[str(frame_id)] for frame_id in diagnostic_ids],
        dtype=np.int64,
    )


def _facing_from_poses(poses: NDArray[np.float64]) -> NDArray[np.float64]:
    """Recover the SMPL root's +Z facing axis from axis-angle poses."""

    from scipy.spatial.transform import Rotation

    roots = Rotation.from_rotvec(np.asarray(poses, dtype=np.float64)[:, :3]).as_matrix()
    return roots[:, :, 2].astype(np.float64)


def save_bad_frame_diagnosis(result: PoseFitResult, output_path: str | Path) -> None:
    """Save bad-frame diagnostics as a separate JSON sidecar."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The sidecar intentionally repeats only concise review information; numeric
    # diagnostics remain authoritative in the NPZ.
    frame_ids = _string_vector(result.frame_ids, "frame_ids")
    bad_frame_ids = _string_vector(result.bad_frame_ids, "bad_frame_ids")
    bad_frame_indices = _diagnostic_frame_indices(frame_ids, bad_frame_ids)
    payload = {
        "bad_frames": [
            {
                "frame_index": int(frame_index),
                "frame_id": str(frame_id),
                "reason": str(reason),
            }
            for frame_index, frame_id, reason in zip(
                bad_frame_indices,
                result.bad_frame_ids,
                result.bad_frame_reasons,
                strict=True,
            )
        ]
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _load_frame_string_array(data, key: str, fallback_key: str | None = None):
    if key in data:
        return np.asarray(data[key])
    if fallback_key is not None and fallback_key in data:
        return np.asarray(data[fallback_key])
    return np.asarray([], dtype=str)


def _load_source_frame_ids(data):
    if "frame_ids" in data and "source_frame_ids" in data:
        return np.asarray(data["source_frame_ids"])
    return np.asarray([], dtype=str)


def _source_joint_names(result: PoseFitResult) -> NDArray[np.str_]:
    if result.source_joint_names is not None:
        return result.source_joint_names
    return np.asarray([], dtype=str)


def _pose_joint_names(result: PoseFitResult) -> NDArray[np.str_]:
    if result.target_joint_names is not None:
        return result.target_joint_names
    return np.asarray([f"target_{idx:02d}" for idx in range(result.target_joints.shape[1])], dtype=str)


def _normalized_time_deltas(frame_times: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(frame_times) < 2:
        return np.empty((0,), dtype=np.float64)
    deltas = np.diff(frame_times)
    positive = deltas[deltas > 0]
    if len(positive) == 0:
        return np.ones_like(deltas, dtype=np.float64)
    # Normalize by median cadence so smoothness weights remain comparable across
    # datasets expressed in different time units or frame rates.
    median = float(np.median(positive))
    if median < 1e-8:
        median = 1.0
    normalized = deltas / median
    return np.maximum(normalized, 1e-3).astype(np.float64)


def _root_rotvecs_from_frames(root_frames: NDArray[np.float64]) -> NDArray[np.float64]:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(root_frames).as_rotvec().astype(np.float64)


def _smooth_root_frames(
    root_frames: NDArray[np.float64],
    frame_times: NDArray[np.float64],
    window: int,
    *,
    max_normalized_gap: float = 2.0,
) -> NDArray[np.float64]:
    """Smooth root axes within declared time segments, then rebuild rotations."""
    if window <= 1 or root_frames.shape[0] < 3:
        return root_frames.copy()

    smoothed_left = _smooth_points_by_time(
        root_frames[:, :, 0],
        frame_times,
        window=window,
        max_normalized_gap=max_normalized_gap,
    )
    smoothed_up = _smooth_points_by_time(
        root_frames[:, :, 1],
        frame_times,
        window=window,
        max_normalized_gap=max_normalized_gap,
    )
    smoothed_facing = _smooth_points_by_time(
        root_frames[:, :, 2],
        frame_times,
        window=window,
        max_normalized_gap=max_normalized_gap,
    )

    out = np.empty_like(root_frames)
    for idx, (left_hint, up_hint, facing_hint) in enumerate(
        zip(smoothed_left, smoothed_up, smoothed_facing, strict=True)
    ):
        facing = _normalize_np(facing_hint)
        # Re-orthogonalize smoothed axes because averaging rotation-matrix columns
        # does not itself produce a valid rotation.
        up = up_hint - np.sum(up_hint * facing) * facing
        if np.linalg.norm(up) < 1e-6:
            up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
            up = up - np.sum(up * facing) * facing
        up = _normalize_np(up)
        left = _normalize_np(np.cross(up, facing))
        if np.sum(left * left_hint) < 0:
            left = -left
            up = -up
        out[idx] = np.stack([left, up, facing], axis=1)
    return out


def _smooth_points_by_time(
    points: NDArray[np.float64],
    frame_times: NDArray[np.float64],
    *,
    window: int,
    max_normalized_gap: float = 2.0,
) -> NDArray[np.float64]:
    """Smooth points independently inside source-time continuity segments."""

    if window <= 1 or len(points) < 3:
        return points.copy()
    out = points.copy()
    # Do not smooth across large source-time gaps, which may separate distinct
    # motion fragments even when stored in one fitting request.
    for start, end in _contiguous_time_segments(
        frame_times,
        max_normalized_gap=max_normalized_gap,
    ):
        if end - start < 3:
            continue
        out[start:end] = smooth_points(points[start:end], window=window)
    return out


def _contiguous_time_segments(
    frame_times: NDArray[np.float64],
    *,
    max_normalized_gap: float = 2.0,
) -> list[tuple[int, int]]:
    """Return half-open ranges separated by normalized source-time gaps."""

    if len(frame_times) == 0:
        return []
    normalized = _normalized_time_deltas(frame_times)
    breaks = np.flatnonzero(normalized > max_normalized_gap) + 1
    starts = np.concatenate([np.asarray([0]), breaks])
    ends = np.concatenate([breaks, np.asarray([len(frame_times)])])
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def _normalize_np(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("cannot normalize a near-zero vector")
    return vector / norm


def _zero_body_pose_mats(batch_size: int, *, device: str):
    import torch

    return torch.eye(3, dtype=torch.float32, device=device).view(1, 1, 3, 3).repeat(batch_size, 23, 1, 1)


def _forward_pose(model, vposer, betas_batch, root_orient, trans, latent, fixed_smpl_joint_indices=()):
    import torch
    from smplx.lbs import batch_rodrigues

    batch_size = latent.shape[0]
    # VPoser supplies 21 body joints. Append identity rotations for the two base-
    # SMPL hand joints to complete the 23-joint local body pose.
    body21 = vposer.decode(latent)
    identity = torch.eye(3, dtype=body21.dtype, device=body21.device).view(1, 1, 3, 3)
    body_pose = torch.cat([body21, identity.repeat(batch_size, 2, 1, 1)], dim=1)
    body_pose = _apply_identity_rotations(body_pose, fixed_smpl_joint_indices)
    root_mats = batch_rodrigues(root_orient).view(batch_size, 1, 3, 3)
    output = model(
        betas=betas_batch,
        body_pose=body_pose,
        global_orient=root_mats,
        transl=trans,
        pose2rot=False,
    )
    return {
        "joints": output.joints,
        "vertices": output.vertices,
        "body_pose": body_pose,
        "root_mats": root_mats[:, 0],
    }


def _weighted_huber(residual, weights, *, delta: float):
    import torch

    abs_res = torch.abs(residual)
    quadratic = torch.minimum(abs_res, torch.as_tensor(delta, dtype=residual.dtype, device=residual.device))
    linear = abs_res - quadratic
    # Sum xyz within each target before applying its profile weight, then average
    # across frames and targets.
    huber = 0.5 * quadratic.square() + delta * linear
    return torch.mean(huber.sum(dim=-1) * weights)


def _temporal_velocity_loss(
    values,
    normalized_deltas,
    *,
    transition_weights=None,
):
    if values.shape[0] < 2:
        return values.square().sum() * 0.0
    scale = _delta_view(normalized_deltas, values)
    velocity = (values[1:] - values[:-1]) / scale
    per_transition = velocity.square().reshape(velocity.shape[0], -1).mean(dim=1)
    return _weighted_temporal_mean(per_transition, transition_weights)


def _temporal_acceleration_loss(
    values,
    normalized_deltas,
    *,
    transition_weights=None,
):
    import torch

    if values.shape[0] < 3:
        return values.square().sum() * 0.0
    scale = _delta_view(normalized_deltas, values)
    velocity = (values[1:] - values[:-1]) / scale
    acceleration = velocity[1:] - velocity[:-1]
    per_transition = acceleration.square().reshape(acceleration.shape[0], -1).mean(dim=1)
    acceleration_weights = None
    if transition_weights is not None:
        acceleration_weights = torch.minimum(
            transition_weights[:-1],
            transition_weights[1:],
        )
    return _weighted_temporal_mean(per_transition, acceleration_weights)


def _weighted_temporal_mean(values, weights=None):
    """Average temporal terms while allowing declared gaps to contribute zero."""

    import torch

    if weights is None:
        return values.mean()
    normalized = weights.to(dtype=values.dtype, device=values.device).reshape(-1)
    if normalized.shape != values.shape:
        raise ValueError("temporal weights must match the number of transitions")
    denominator = torch.sum(normalized)
    if bool(denominator <= 0.0):
        return values.sum() * 0.0
    return torch.sum(values * normalized) / denominator


def _delta_view(normalized_deltas, values):
    return normalized_deltas.reshape((normalized_deltas.shape[0],) + (1,) * (values.ndim - 1))


def _root_facing_loss(root_mats, target_facing):
    import torch
    from torch.nn import functional as F

    root_facing = F.normalize(root_mats[:, :, 2], dim=-1)
    target = F.normalize(target_facing, dim=-1)
    return torch.mean((1.0 - torch.sum(root_facing * target, dim=-1)).square())


def _root_frame_loss(root_mats, target_root_frames, *, frame_weights=None):
    import torch
    from torch.nn import functional as F

    root = F.normalize(root_mats, dim=1)
    target = F.normalize(target_root_frames, dim=1)
    axis_dots = torch.sum(root * target, dim=1)
    # Facing (+Z) is more observable than left/up in sparse skeletons, so it
    # receives full weight while the other root axes stabilize roll and tilt.
    axis_weights = torch.as_tensor([0.5, 0.5, 1.0], dtype=root.dtype, device=root.device)
    per_frame = torch.mean((1.0 - axis_dots).square() * axis_weights, dim=1)
    if frame_weights is None:
        return per_frame.mean()
    normalized = frame_weights.to(dtype=per_frame.dtype, device=per_frame.device).reshape(-1)
    if normalized.shape != per_frame.shape:
        raise ValueError("root frame weights must match the number of frames")
    return torch.sum(per_frame * normalized) / torch.clamp(
        torch.sum(normalized),
        min=torch.finfo(per_frame.dtype).eps,
    )


def _apply_identity_rotations(body_pose, fixed_smpl_joint_indices):
    import torch

    if not fixed_smpl_joint_indices:
        return body_pose

    identity = torch.eye(3, dtype=body_pose.dtype, device=body_pose.device)
    fixed = body_pose.clone()
    seen: set[int] = set()
    for joint_index in fixed_smpl_joint_indices:
        if joint_index in seen:
            raise ValueError(f"duplicate fixed SMPL joint index {joint_index}")
        if joint_index <= 0 or joint_index > body_pose.shape[1]:
            raise ValueError(
                f"fixed SMPL joint index {joint_index} must identify a body joint in "
                f"[1, {body_pose.shape[1]}]"
            )
        seen.add(int(joint_index))
        # body_pose omits global joint zero, hence the one-position offset from
        # canonical SMPL joint indices.
        fixed[:, joint_index - 1] = identity
    return fixed


def _compose_axis_angle_poses(root_mats: NDArray[np.float64], body_mats: NDArray[np.float64]) -> NDArray[np.float64]:
    from scipy.spatial.transform import Rotation

    if root_mats.ndim != 3 or root_mats.shape[1:] != (3, 3):
        raise ValueError("root rotation matrices must have shape (T, 3, 3)")
    if body_mats.shape != (root_mats.shape[0], 23, 3, 3):
        raise ValueError("body rotation matrices must have shape (T, 23, 3, 3)")
    if not np.all(np.isfinite(root_mats)) or not np.all(np.isfinite(body_mats)):
        raise ValueError("pose rotation matrices contain non-finite values")
    frames = root_mats.shape[0]
    # Flatten in canonical root-then-23-body order before emitting AMASS's 72
    # axis-angle values per frame.
    all_mats = np.concatenate([root_mats[:, None], body_mats], axis=1)
    aa = Rotation.from_matrix(all_mats.reshape(-1, 3, 3)).as_rotvec().reshape(frames, 24, 3)
    return aa.reshape(frames, 72).astype(np.float64)
