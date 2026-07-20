# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Profile-driven sparse skeleton shape and pose fitting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json

import numpy as np
from numpy.typing import NDArray

from .limbs import LimbLengthSummary
from .pose_fit import (
    DEFAULT_POSE_WEIGHTS,
    PoseFitResult,
    _compose_axis_angle_poses,
    _forward_pose,
    _root_frame_loss,
    _root_rotvecs_from_frames,
    _smooth_points_by_time,
    _smooth_root_frames,
    _temporal_acceleration_loss,
    _temporal_velocity_loss,
    _weighted_huber,
    save_pose_result,
)
from .progress import ProgressCallback
from .profiles import (
    SMPL_JOINT_INDEX,
    SkeletonProfile,
    evaluate_smpl_targets_torch,
    evaluate_source_targets,
    root_frame_from_targets,
)
from .shape_fit import ShapeFitResult, save_shape_result
from .skeleton_data import SkeletonDataset, SkeletonFrame


_SMPL_SIDE_INDEX_PAIRS = (
    (1, 2),    # hips
    (4, 5),    # knees
    (7, 8),    # ankles
    (10, 11),  # feet
    (13, 14),  # collars
    (16, 17),  # shoulders
    (18, 19),  # elbows
    (20, 21),  # wrists
    (22, 23),  # hands/end effectors
)


@dataclass(frozen=True)
class RejectedPoseFrame:
    """One input frame excluded from AMASS clips, with auditable evidence."""

    selected_index: int
    dataset_index: int
    frame_id: str
    source_frame_id: str
    reason: str
    vposer_energy_original: float
    vposer_energy_swapped: float
    vposer_energy_improvement: float
    shoulder_projection_ratio: float
    bbox_width_to_shoulder_breadth: float


@dataclass(frozen=True)
class PoseFitSegment:
    """One contiguous AMASS-compatible clip produced from accepted input frames."""

    segment_index: int
    selected_start_index: int
    selected_stop_index: int
    dataset_start_index: int
    dataset_end_index: int
    result: PoseFitResult
    output_path: Path


@dataclass(frozen=True)
class SegmentedPoseFitResult:
    """Segmented pose-fit outputs and their parent-sequence provenance."""

    parent_sequence_id: str
    input_frame_count: int
    segments: tuple[PoseFitSegment, ...]
    rejected_frames: tuple[RejectedPoseFrame, ...]
    source_gap_after_indices: tuple[int, ...]
    manifest_path: Path


def fit_profile_shape(
    dataset: SkeletonDataset,
    sequence_ids: tuple[str, ...],
    *,
    model_root: str | Path = "models/smpl_models",
    genders=("neutral", "male", "female"),
    num_betas: int = 10,
    iterations: int = 300,
    beta_l2: float = 1e-3,
    lr: float = 0.04,
    device: str = "cpu",
    progress: ProgressCallback | None = None,
) -> ShapeFitResult:
    """Fit profile-defined subject-level SMPL betas from target limb medians."""
    _require_positive_int(iterations, "shape iterations")
    _require_positive_int(num_betas, "number of betas")
    if int(num_betas) != 10:
        raise ValueError("base-SMPL output requires exactly 10 shape coefficients")
    _require_positive_float(lr, "shape learning rate")
    _require_nonnegative_float(beta_l2, "shape beta L2 weight")
    normalized_genders = tuple(str(value).lower() for value in genders)
    if not normalized_genders:
        raise ValueError("at least one SMPL gender must be requested")
    if len(set(normalized_genders)) != len(normalized_genders):
        raise ValueError("requested SMPL genders must not contain duplicates")
    invalid_genders = set(normalized_genders) - {"neutral", "male", "female"}
    if invalid_genders:
        raise ValueError(f"unsupported SMPL genders: {sorted(invalid_genders)}")
    profile = dataset.profile
    # Shape is inferred from robust limb medians across the selected subject
    # sequences; pose variation should not become a shape coefficient.
    observations = summarize_profile_limb_lengths(dataset, sequence_ids)
    load_errors: dict[str, str] = {}
    best: ShapeFitResult | None = None
    # Model files are gender-specific. Fit each requested candidate independently
    # and select by the same objective instead of using a heuristic classifier.
    for gender in normalized_genders:
        try:
            candidate = _fit_profile_gender(
                profile,
                observations,
                sequence_ids,
                model_root=Path(model_root),
                gender=str(gender),
                num_betas=num_betas,
                iterations=iterations,
                beta_l2=beta_l2,
                lr=lr,
                device=device,
                progress=progress,
            )
        except Exception as exc:
            load_errors[str(gender)] = f"{type(exc).__name__}: {exc}"
            continue
        if best is None or candidate.fit_metrics["loss"] < best.fit_metrics["loss"]:
            best = candidate
    if best is None:
        detail = "; ".join(f"{gender}: {error}" for gender, error in load_errors.items())
        raise RuntimeError(f"could not fit any requested SMPL gender ({detail})")
    if load_errors:
        best.fit_metrics["skipped_genders"] = json.dumps(load_errors, sort_keys=True)
    best.fit_metrics["profile"] = profile.name
    best.fit_metrics["shape_frame_selection"] = observations.selection_mode
    best.fit_metrics["shape_frame_count"] = float(observations.count)
    if observations.frame_ids:
        best.fit_metrics["shape_frame_ids"] = json.dumps(observations.frame_ids)
    return best


def fit_profile_pose(
    dataset: SkeletonDataset,
    sequence_id: str,
    *,
    betas: NDArray[np.float64],
    gender: str,
    model_root: str | Path = "models/smpl_models",
    vposer_checkpoint: str | Path = "models/vposer_v1_0/snapshots/TR00_E096.pt",
    frame_ids: list[str] | None = None,
    max_frames: int | None = None,
    iterations: int = 250,
    lr: float = 0.03,
    device: str = "cpu",
    weights: dict[str, float] | None = None,
    diagnose_limb_outliers: bool = True,
    apply_pose_analysis: bool = True,
    vposer_prior_logprob_threshold: float | None = None,
    progress: ProgressCallback | None = None,
    progress_label: str = "pose fit",
    _target_side_swap_pairs: tuple[tuple[int, int], ...] = (),
    _sampling_stride_override: int | None = None,
) -> PoseFitResult:
    """Fit one profile-defined sequence with fixed subject shape.

    The private target-swap argument supports counterfactual diagnosis in
    :func:`fit_profile_pose_segments`; public callers should leave it unchanged.
    """
    import torch
    import smplx
    from smplx.lbs import batch_rodrigues

    from .vposer import load_vposer

    profile = dataset.profile
    _require_positive_int(iterations, "pose iterations")
    _require_positive_float(lr, "pose learning rate")
    if max_frames is not None:
        _require_positive_int(max_frames, "max frames")
    if frame_ids is not None and max_frames is not None:
        raise ValueError("frame_ids and max_frames are mutually exclusive")
    beta_values = np.asarray(betas, dtype=np.float64).reshape(-1)
    if beta_values.shape != (10,) or not np.all(np.isfinite(beta_values)):
        raise ValueError("betas must contain ten finite base-SMPL coefficients")
    normalized_gender = str(gender).lower()
    if normalized_gender not in {"neutral", "male", "female"}:
        raise ValueError("gender must be neutral, male, or female")
    if profile.dataset.frame_rate is None:
        raise ValueError(
            "profile dataset.frame_rate is required to emit AMASS-compatible timing"
        )
    _require_positive_float(profile.dataset.frame_rate, "dataset frame rate")
    overrides = weights or {}
    unknown_weights = set(overrides) - set(DEFAULT_POSE_WEIGHTS)
    if unknown_weights:
        raise ValueError(f"unknown pose weights: {sorted(unknown_weights)}")
    # Profiles may tune shared objective defaults for their noise regime; CLI
    # overrides remain the final, explicit authority for one run.
    weights = {
        **DEFAULT_POSE_WEIGHTS,
        **profile.fit_defaults.pose_weights,
        **overrides,
    }
    for name, value in weights.items():
        _require_nonnegative_float(value, f"pose weight {name}")
    if vposer_prior_logprob_threshold is not None and not np.isfinite(
        float(vposer_prior_logprob_threshold)
    ):
        raise ValueError("VPoser prior log-probability threshold must be finite")
    # Frame selection is resolved before cadence calculation because uniform
    # subsampling changes the truthful output frame rate.
    frames = _select_profile_frames(dataset, sequence_id, frame_ids=frame_ids, max_frames=max_frames)
    if not frames:
        raise ValueError(f"no frames selected for sequence {sequence_id}")
    frame_positions_np, sampling_stride = _selected_frame_positions(
        dataset,
        sequence_id,
        frames,
    )
    if _sampling_stride_override is not None:
        _require_positive_int(_sampling_stride_override, "sampling stride override")
        if len(frame_positions_np) > 1 and sampling_stride != _sampling_stride_override:
            raise ValueError("sampling stride override disagrees with selected frames")
        sampling_stride = int(_sampling_stride_override)
    output_frame_rate = float(profile.dataset.frame_rate) / sampling_stride

    target_np = np.stack([evaluate_source_targets(profile, frame.source_joints) for frame in frames], axis=0)
    if _target_side_swap_pairs:
        # Counterfactual diagnostic only: exchange semantic target rows in a
        # private copy without mutating source annotations or profile mappings.
        target_np = target_np.copy()
        for first_index, second_index in _target_side_swap_pairs:
            target_np[:, [first_index, second_index]] = target_np[
                :, [second_index, first_index]
            ]
    if not np.all(np.isfinite(target_np)):
        raise ValueError("selected source targets contain non-finite values")
    # Analyze every positional stream through the same profile-declared limb
    # bounds. Short isolated outlier runs are downweighted; persistent runs are
    # only recorded, never silently interpolated or discarded.
    if apply_pose_analysis:
        detected_bad_frames, target_reliability_np, reliability_metrics = (
            _profile_limb_outlier_analysis(profile, frames, target_np)
        )
    else:
        detected_bad_frames = []
        target_reliability_np = np.ones(target_np.shape[:2], dtype=np.float64)
        reliability_metrics = _empty_robust_metrics(profile)
    bad_frames = detected_bad_frames if diagnose_limb_outliers else []
    # Numeric source frame identifiers are used only to segment regularization
    # across real gaps. Serialized output cadence remains the profile rate and
    # source-position stride resolved above.
    frame_times_np = _frame_times(frames)
    # Initialize the global root independently from body pose, then smooth its
    # observed axes only across contiguous source-time regions.
    raw_root_frames_np = np.stack([root_frame_from_targets(profile, target) for target in target_np], axis=0)
    root_frames_np = _smooth_root_frames(
        raw_root_frames_np,
        frame_times_np,
        window=5,
        max_normalized_gap=profile.robust_fitting.temporal_gap_factor,
    )
    facing_np = root_frames_np[:, :, 2]
    frame_deltas_np = np.diff(frame_times_np)
    time_deltas_np = _normalized_time_deltas(frame_times_np)
    transition_reliability_np = (
        time_deltas_np <= profile.robust_fitting.temporal_gap_factor
    ).astype(np.float32)
    if diagnose_limb_outliers:
        for transition_index in np.flatnonzero(transition_reliability_np == 0.0):
            next_index = int(transition_index) + 1
            _merge_frame_diagnosis(
                bad_frames,
                frames[next_index],
                (
                    f"source_frame_gap={frame_deltas_np[int(transition_index)]:g}; "
                    f"normalized_gap={time_deltas_np[int(transition_index)]:g}; "
                    "robust_policy=temporal_segment_break_no_interpolation"
                ),
            )

    model = smplx.create(
        str(model_root),
        model_type="smpl",
        gender=normalized_gender,
        ext="pkl",
        batch_size=len(frames),
        num_betas=len(beta_values),
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    vposer = load_vposer(vposer_checkpoint, device=device)
    target = torch.as_tensor(target_np, dtype=torch.float32, device=device)
    target_root_frames = torch.as_tensor(root_frames_np, dtype=torch.float32, device=device)
    target_facing = torch.as_tensor(facing_np, dtype=torch.float32, device=device)
    time_deltas = torch.as_tensor(time_deltas_np, dtype=torch.float32, device=device)
    profile_keypoint_weights = torch.as_tensor(
        [profile.keypoint_weights[name] for name in profile.target_names],
        dtype=torch.float32,
        device=device,
    )
    target_reliability = torch.as_tensor(
        target_reliability_np,
        dtype=torch.float32,
        device=device,
    )
    keypoint_weights = target_reliability * profile_keypoint_weights[None]
    root_target_names = {
        profile.root_initialization.pelvis,
        *profile.root_initialization.up,
        *(
            name
            for pair in profile.root_initialization.left_pairs
            for name in pair
        ),
    }
    root_target_indices = [profile.target_index[name] for name in root_target_names]
    root_reliability = torch.as_tensor(
        np.min(target_reliability_np[:, root_target_indices], axis=1),
        dtype=torch.float32,
        device=device,
    )
    transition_reliability = torch.as_tensor(
        transition_reliability_np,
        dtype=torch.float32,
        device=device,
    )
    betas_tensor = torch.as_tensor(beta_values.astype(np.float32), device=device).view(1, -1)
    betas_batch = betas_tensor.repeat(len(frames), 1)

    root_init_np = _root_rotvecs_from_frames(root_frames_np)
    root_init = torch.as_tensor(root_init_np, dtype=torch.float32, device=device)
    body_pose_init = _zero_body_pose_mats(len(frames), device=device)
    pelvis_index = profile.target_index[profile.root_initialization.pelvis]
    # Align the neutral model pelvis to each observed pelvis for a translation
    # initialization that does not depend on optimized body articulation.
    with torch.no_grad():
        root_mat = batch_rodrigues(root_init).view(len(frames), 1, 3, 3)
        out = model(
            betas=betas_batch,
            body_pose=body_pose_init,
            global_orient=root_mat,
            transl=torch.zeros((len(frames), 3), dtype=torch.float32, device=device),
            pose2rot=False,
        )
        neutral_targets = evaluate_smpl_targets_torch(profile, out.joints, out.vertices)
        # Global orientation rotates about this shaped rest-pelvis location.
        # Retain it so serialization can change world frames without shifting
        # the reconstructed surface by the implicit SMPL rotation pivot.
        root_joint_offset_np = out.joints[0, 0].detach().cpu().numpy().astype(np.float64)
        trans_init = target[:, pelvis_index] - neutral_targets[:, pelvis_index]
        trans_init = torch.as_tensor(
            _smooth_points_by_time(
                trans_init.detach().cpu().numpy(),
                frame_times_np,
                window=5,
                max_normalized_gap=profile.robust_fitting.temporal_gap_factor,
            ),
            dtype=torch.float32,
            device=device,
        )

    root_orient = torch.nn.Parameter(root_init.clone())
    trans = torch.nn.Parameter(trans_init.clone())
    # A separate latent per frame permits motion while temporal losses regularize
    # the sequence; shape remains fixed through ``betas_batch``.
    latent = torch.nn.Parameter(torch.zeros((len(frames), 32), dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([root_orient, trans, latent], lr=lr)

    metric_values: dict[str, float] = {}
    if progress is not None:
        progress(progress_label, 0, iterations, None)
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad()
        forward = _forward_pose(
            model,
            vposer,
            betas_batch,
            root_orient,
            trans,
            latent,
            fixed_smpl_joint_indices=profile.fixed_smpl_joints,
        )
        selected = evaluate_smpl_targets_torch(profile, forward["joints"], forward["vertices"])
        residual = selected - target
        kp_loss = _weighted_huber(residual, keypoint_weights, delta=0.04)
        vector_alignment_loss = _profile_vector_alignment_loss(
            profile,
            selected,
            target,
            target_reliability,
        )
        root_face_loss = _root_frame_loss(
            forward["root_mats"],
            target_root_frames,
            frame_weights=root_reliability,
        )
        # Combine shared objective terms; profile YAML supplies per-target and vector-specific weights.
        loss = weights["keypoint"] * kp_loss
        loss = loss + weights["latent"] * torch.mean(latent.square())
        loss = loss + weights["root_facing"] * root_face_loss
        loss = loss + weights["vector_alignment"] * vector_alignment_loss
        loss = loss + weights["fixed_joint"] * _profile_fixed_joint_loss(forward["body_pose"], profile.fixed_smpl_joints)
        # Velocity and acceleration operate in normalized source time so uniform
        # frame skipping does not unintentionally strengthen smoothness.
        if len(frames) > 1:
            loss = loss + weights["trans_smooth"] * _temporal_velocity_loss(
                trans,
                time_deltas,
                transition_weights=transition_reliability,
            )
            loss = loss + weights["root_smooth"] * _temporal_velocity_loss(
                root_orient,
                time_deltas,
                transition_weights=transition_reliability,
            )
            loss = loss + weights["latent_smooth"] * _temporal_velocity_loss(
                latent,
                time_deltas,
                transition_weights=transition_reliability,
            )
        if len(frames) > 2:
            loss = loss + weights["joint_accel"] * _temporal_acceleration_loss(
                selected,
                time_deltas,
                transition_weights=transition_reliability,
            )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("pose optimization produced a non-finite loss")
        loss.backward()
        optimizer.step()
        if not all(bool(torch.all(torch.isfinite(value))) for value in (root_orient, trans, latent)):
            raise FloatingPointError("pose optimization produced non-finite parameters")
        metric_values = {
            "loss": float(loss.detach().cpu()),
            "keypoint_loss": float(kp_loss.detach().cpu()),
            "vector_alignment_loss": float(vector_alignment_loss.detach().cpu()),
            "root_facing_loss": float(root_face_loss.detach().cpu()),
        }
        if progress is not None:
            progress(
                progress_label,
                iteration,
                iterations,
                f"loss={metric_values['loss']:.6g}",
            )

    with torch.no_grad():
        forward = _forward_pose(
            model,
            vposer,
            betas_batch,
            root_orient,
            trans,
            latent,
            fixed_smpl_joint_indices=profile.fixed_smpl_joints,
        )
        fitted_targets = evaluate_smpl_targets_torch(profile, forward["joints"], forward["vertices"])
        per_joint_errors = torch.linalg.norm(fitted_targets - target, dim=-1)
        root_facing = forward["root_mats"][:, :, 2]
        root_dot = torch.sum(root_facing * target_facing, dim=-1)
        body_pose_np = forward["body_pose"].detach().cpu().numpy()
        root_np = forward["root_mats"].detach().cpu().numpy()
        poses = _compose_axis_angle_poses(root_np, body_pose_np)
        fitted_np = fitted_targets.detach().cpu().numpy()
        err_np = per_joint_errors.detach().cpu().numpy()
        dot_np = root_dot.detach().cpu().numpy()
        latent_np = latent.detach().cpu().numpy()
        # VPoser's standard-normal latent prior gives an interpretable per-frame
        # energy and log probability without a separate model forward pass.
        vposer_prior_energy_np = 0.5 * np.sum(np.square(latent_np), axis=1)
        vposer_prior_logprob_np = (
            -vposer_prior_energy_np - 0.5 * latent_np.shape[1] * np.log(2.0 * np.pi)
        )
        trans_np = trans.detach().cpu().numpy()
        finite_outputs = (
            poses,
            trans_np,
            fitted_np,
            err_np,
            dot_np,
            latent_np,
            vposer_prior_energy_np,
            vposer_prior_logprob_np,
        )
        if not all(np.all(np.isfinite(value)) for value in finite_outputs):
            raise FloatingPointError("pose optimization produced non-finite output values")
        raw_facing = raw_root_frames_np[:, :, 2]
        smoothed_facing = root_frames_np[:, :, 2]
        root_target_smoothing_angles = np.degrees(
            np.arccos(np.clip(np.sum(raw_facing * smoothed_facing, axis=1), -1.0, 1.0))
        )
        metric_values.update(
            {
                "mean_joint_error": float(np.mean(err_np)),
                "median_joint_error": float(np.median(err_np)),
                "max_joint_error": float(np.max(err_np)),
                "mean_root_facing_dot": float(np.mean(dot_np)),
                "min_root_facing_dot": float(np.min(dot_np)),
                "mean_vposer_prior_energy": float(np.mean(vposer_prior_energy_np)),
                "max_vposer_prior_energy": float(np.max(vposer_prior_energy_np)),
                "mean_vposer_prior_logprob": float(np.mean(vposer_prior_logprob_np)),
                "min_vposer_prior_logprob": float(np.min(vposer_prior_logprob_np)),
                "frames": float(len(frames)),
                "input_frames": float(len(frames)),
                "bad_frames": float(len(bad_frames)),
                "dropped_frames": 0.0,
                "pose_analysis_enabled": float(apply_pose_analysis),
                "iterations": float(iterations),
                "source_mocap_framerate": float(profile.dataset.frame_rate),
                "output_mocap_framerate": float(output_frame_rate),
                "source_sampling_stride": float(sampling_stride),
                "median_frame_delta": float(np.median(frame_deltas_np)) if len(frame_deltas_np) else 0.0,
                "max_frame_delta": float(np.max(frame_deltas_np)) if len(frame_deltas_np) else 0.0,
                "max_normalized_frame_delta": float(np.max(time_deltas_np)) if len(time_deltas_np) else 0.0,
                "temporal_segment_breaks": float(
                    np.count_nonzero(transition_reliability_np == 0.0)
                ),
                "mean_root_target_smoothing_degrees": float(np.mean(root_target_smoothing_angles)),
                "max_root_target_smoothing_degrees": float(np.max(root_target_smoothing_angles)),
                "profile": profile.name,
                **_rotation_continuity_metrics(
                    root_np,
                    body_pose_np,
                    transition_reliability_np,
                ),
                **reliability_metrics,
                **{f"weight_{name}": float(value) for name, value in weights.items()},
            }
        )

    # Prior filtering also records diagnoses rather than dropping frames, so
    # timing and source IDs remain one-to-one with the fitted output.
    if vposer_prior_logprob_threshold is not None:
        low_prior_indices = np.flatnonzero(vposer_prior_logprob_np < vposer_prior_logprob_threshold)
        for idx in low_prior_indices:
            _merge_frame_diagnosis(
                bad_frames,
                frames[int(idx)],
                (
                    f"vposer_prior_logprob={vposer_prior_logprob_np[idx]:.3f}"
                    f"<threshold={vposer_prior_logprob_threshold:.3f}; "
                    f"energy={vposer_prior_energy_np[idx]:.3f}"
                ),
            )
        metric_values["vposer_prior_logprob_threshold"] = float(vposer_prior_logprob_threshold)
        metric_values["vposer_prior_filter_bad_frames"] = float(len(low_prior_indices))

    # Keep diagnostics in output order even when gap-only or prior diagnoses
    # were appended after the initial limb scan.
    frame_order = {frame.frame_id: index for index, frame in enumerate(frames)}
    bad_frames.sort(key=lambda item: frame_order[item[0].frame_id])
    metric_values["bad_frames"] = float(len(bad_frames))

    subject_ids = {frame.subject_id for frame in frames}
    return PoseFitResult(
        poses=poses,
        trans=trans_np.astype(np.float64),
        betas=beta_values,
        gender=normalized_gender,
        frame_ids=np.asarray([frame.frame_id for frame in frames]),
        source_frame_ids=np.asarray([frame.source_frame_id or "" for frame in frames]),
        target_joints=target_np.astype(np.float64),
        fitted_joints=fitted_np.astype(np.float64),
        facing=facing_np.astype(np.float64),
        root_facing_dot=dot_np.astype(np.float64),
        vposer_prior_energy=vposer_prior_energy_np.astype(np.float64),
        vposer_prior_logprob=vposer_prior_logprob_np.astype(np.float64),
        per_joint_errors=err_np.astype(np.float64),
        bad_frame_ids=np.asarray([frame.frame_id for frame, _ in bad_frames]),
        bad_frame_reasons=np.asarray([reason for _, reason in bad_frames]),
        dropped_frame_ids=np.asarray([], dtype=str),
        dropped_frame_reasons=np.asarray([], dtype=str),
        fit_metrics=metric_values,
        profile=profile.name,
        source_joint_names=np.asarray(profile.joint_names),
        target_joint_names=np.asarray(profile.target_names),
        source_sequence_id=str(sequence_id),
        subject_id=next(iter(subject_ids)) if len(subject_ids) == 1 else ",".join(sorted(subject_ids)),
        # Serialized time starts at zero and follows the adjusted uniform cadence
        # required by the AMASS-style contract.
        times=_serialized_pose_times(len(frames), output_frame_rate),
        mocap_framerate=output_frame_rate,
        root_joint_offset=root_joint_offset_np,
    )


def fit_profile_pose_segments(
    dataset: SkeletonDataset,
    sequence_id: str,
    *,
    betas: NDArray[np.float64],
    gender: str,
    output_dir: str | Path,
    model_root: str | Path = "models/smpl_models",
    vposer_checkpoint: str | Path = "models/vposer_v1_0/snapshots/TR00_E096.pt",
    frame_ids: list[str] | None = None,
    max_frames: int | None = None,
    iterations: int = 250,
    lr: float = 0.03,
    device: str = "cpu",
    weights: dict[str, float] | None = None,
    diagnose_limb_outliers: bool = True,
    vposer_prior_logprob_threshold: float | None = None,
    progress: ProgressCallback | None = None,
) -> SegmentedPoseFitResult:
    """Fit, reject, and split one noisy source recording into valid clips.

    Possible L/R label failures are diagnosed counterfactually without changing
    source annotations. A frame is rejected when it is side-on according to the
    profile's geometric threshold and swapping all inferable L/R targets
    materially lowers its VPoser energy. Source-time gaps and rejected frames
    become clip boundaries; they are never interpolated or compressed.
    """

    profile = dataset.profile
    analysis = profile.pose_analysis
    robust = profile.robust_fitting
    frames = _select_profile_frames(
        dataset,
        str(sequence_id),
        frame_ids=frame_ids,
        max_frames=max_frames,
    )
    if not frames:
        raise ValueError(f"no frames selected for sequence {sequence_id}")
    frame_positions, sampling_stride = _selected_frame_positions(
        dataset,
        str(sequence_id),
        frames,
    )
    selected_ids = [frame.frame_id for frame in frames]

    # This first pass supplies the original-label VPoser energy and ordinary
    # quality diagnoses. It is not serialized when the input contains holes.
    preliminary = fit_profile_pose(
        dataset,
        str(sequence_id),
        betas=betas,
        gender=gender,
        model_root=model_root,
        vposer_checkpoint=vposer_checkpoint,
        frame_ids=selected_ids,
        iterations=iterations,
        lr=lr,
        device=device,
        weights=weights,
        diagnose_limb_outliers=(diagnose_limb_outliers and analysis.enabled),
        apply_pose_analysis=analysis.enabled,
        vposer_prior_logprob_threshold=vposer_prior_logprob_threshold,
        progress=progress,
        progress_label="pose analysis" if analysis.enabled else "pose fit",
    )

    rejected_mask = np.zeros(len(frames), dtype=bool)
    rejected: list[RejectedPoseFrame] = []
    side_pairs = _profile_side_target_pairs(profile)
    shoulder_pair = _profile_smpl_target_pair(profile, 16, 17)
    side_diagnosis_available = (
        analysis.enabled
        and analysis.side_swap_detection
        and len(frames) >= 5
        and len(side_pairs) >= 2
        and shoulder_pair is not None
    )
    side_geometry: dict[str, NDArray[np.float64] | float] | None = None
    if side_diagnosis_available:
        # The counterfactual changes only an internal target copy. Original
        # SkeletonFrame objects, raw files, and YAML mappings remain untouched.
        swapped = fit_profile_pose(
            dataset,
            str(sequence_id),
            betas=betas,
            gender=gender,
            model_root=model_root,
            vposer_checkpoint=vposer_checkpoint,
            frame_ids=selected_ids,
            iterations=iterations,
            lr=lr,
            device=device,
            weights=weights,
            diagnose_limb_outliers=False,
            apply_pose_analysis=True,
            vposer_prior_logprob_threshold=None,
            progress=progress,
            progress_label="pose swap check",
            _target_side_swap_pairs=side_pairs,
        )
        energy_mask, improvement = _side_swap_likelihood_mask(
            preliminary.vposer_prior_energy,
            swapped.vposer_prior_energy,
            margin=analysis.side_swap_vposer_energy_margin,
        )
        side_geometry = _side_profile_geometry(
            preliminary,
            shoulder_pair,
            horizontal_axis=analysis.camera_horizontal_axis,
        )
        projection_ratio = np.asarray(
            side_geometry["shoulder_projection_ratio"],
            dtype=np.float64,
        )
        bbox_ratio = np.asarray(
            side_geometry["bbox_width_to_shoulder_breadth"],
            dtype=np.float64,
        )
        side_mask = (
            projection_ratio
            <= analysis.side_profile_max_shoulder_projection_ratio
        )
        rejected_mask = energy_mask & side_mask
        for index in np.flatnonzero(rejected_mask):
            idx = int(index)
            bbox_is_narrow = (
                bbox_ratio[idx] <= analysis.side_profile_bbox_width_ratio
            )
            reason = (
                "possible_reason=anatomical_left_right_label_swap; "
                f"side_profile_shoulder_projection_ratio={projection_ratio[idx]:.3f}"
                f"<=threshold={analysis.side_profile_max_shoulder_projection_ratio:.3f}; "
                f"bbox_width_to_anthropometric_shoulder_breadth={bbox_ratio[idx]:.3f}; "
                f"bbox_side_profile_support={str(bbox_is_narrow).lower()}; "
                f"vposer_energy_original={preliminary.vposer_prior_energy[idx]:.3f}; "
                f"vposer_energy_counterfactual_swap={swapped.vposer_prior_energy[idx]:.3f}; "
                f"vposer_energy_improvement={improvement[idx]:.3f}; "
                "robust_policy=rejected_and_segmented_no_interpolation"
            )
            rejected.append(
                RejectedPoseFrame(
                    selected_index=idx,
                    dataset_index=int(frame_positions[idx]),
                    frame_id=frames[idx].frame_id,
                    source_frame_id=frames[idx].source_frame_id or "",
                    reason=reason,
                    vposer_energy_original=float(
                        preliminary.vposer_prior_energy[idx]
                    ),
                    vposer_energy_swapped=float(swapped.vposer_prior_energy[idx]),
                    vposer_energy_improvement=float(improvement[idx]),
                    shoulder_projection_ratio=float(projection_ratio[idx]),
                    bbox_width_to_shoulder_breadth=float(bbox_ratio[idx]),
                )
            )

    frame_times = _frame_times(frames)
    source_capture_times = _source_capture_times(
        dataset,
        str(sequence_id),
        frames,
        frame_positions,
    )
    normalized_deltas = _normalized_time_deltas(frame_times)
    gap_after = tuple(
        int(index)
        for index in np.flatnonzero(
            normalized_deltas > robust.temporal_gap_factor
        )
    )
    valid_runs = _valid_frame_runs(rejected_mask, gap_after)
    sequence_output_dir = Path(output_dir) / f"seq_{sequence_id}"
    split_output = len(valid_runs) != 1 or bool(rejected) or bool(gap_after)
    segments: list[PoseFitSegment] = []
    for segment_index, (start, stop) in enumerate(valid_runs):
        run_ids = [frame.frame_id for frame in frames[start:stop]]
        reuse_preliminary = (
            not analysis.enabled
            and len(valid_runs) == 1
            and start == 0
            and stop == len(frames)
        )
        if reuse_preliminary:
            fitted = preliminary
        else:
            fitted = fit_profile_pose(
                dataset,
                str(sequence_id),
                betas=betas,
                gender=gender,
                model_root=model_root,
                vposer_checkpoint=vposer_checkpoint,
                frame_ids=run_ids,
                iterations=iterations,
                lr=lr,
                device=device,
                weights=weights,
                diagnose_limb_outliers=(
                    diagnose_limb_outliers and analysis.enabled
                ),
                apply_pose_analysis=analysis.enabled,
                vposer_prior_logprob_threshold=vposer_prior_logprob_threshold,
                progress=progress,
                progress_label=(
                    f"pose segment {segment_index + 1}/{len(valid_runs)}"
                ),
                _sampling_stride_override=sampling_stride,
            )
        fitted = replace(
            fitted,
            source_capture_times=source_capture_times[start:stop].copy(),
            source_dataset_indices=frame_positions[start:stop].copy(),
            fit_metrics={
                **fitted.fit_metrics,
                "parent_selected_start_index": float(start),
                "parent_selected_stop_index": float(stop),
            },
        )
        output_path = (
            sequence_output_dir / f"segment_{segment_index:03d}" / "fit.npz"
            if split_output
            else sequence_output_dir / "fit.npz"
        )
        save_pose_result(fitted, output_path)
        segments.append(
            PoseFitSegment(
                segment_index=segment_index,
                selected_start_index=start,
                selected_stop_index=stop,
                dataset_start_index=int(frame_positions[start]),
                dataset_end_index=int(frame_positions[stop - 1]),
                result=fitted,
                output_path=output_path,
            )
        )

    manifest_path = sequence_output_dir / "segments.json"
    manifest = _segmented_pose_manifest(
        profile,
        str(sequence_id),
        frames,
        frame_positions,
        sampling_stride,
        preliminary,
        tuple(segments),
        tuple(rejected),
        gap_after,
        frame_times,
        normalized_deltas,
        source_capture_times,
        side_geometry,
    )
    _write_json_atomic(manifest_path, manifest)
    return SegmentedPoseFitResult(
        parent_sequence_id=str(sequence_id),
        input_frame_count=len(frames),
        segments=tuple(segments),
        rejected_frames=tuple(rejected),
        source_gap_after_indices=gap_after,
        manifest_path=manifest_path,
    )


def _profile_smpl_target_pair(
    profile: SkeletonProfile,
    left_smpl_index: int,
    right_smpl_index: int,
) -> tuple[int, int] | None:
    """Resolve one canonical SMPL L/R joint pair to profile target indices."""

    targets: dict[int, int] = {}
    for target_index, target in enumerate(profile.targets):
        operation = target.smpl
        if operation.kind == "joint" and operation.joint is not None:
            smpl_index = SMPL_JOINT_INDEX.get(operation.joint)
            if smpl_index is not None:
                targets[smpl_index] = target_index
    if left_smpl_index not in targets or right_smpl_index not in targets:
        return None
    return targets[left_smpl_index], targets[right_smpl_index]


def _side_profile_geometry(
    result: PoseFitResult,
    shoulder_pair: tuple[int, int],
    *,
    horizontal_axis: int,
) -> dict[str, NDArray[np.float64] | float]:
    """Measure side-view evidence from observed and fitted shoulder geometry."""

    targets = np.asarray(result.target_joints, dtype=np.float64)
    fitted = np.asarray(result.fitted_joints, dtype=np.float64)
    left, right = shoulder_pair
    shoulder_vectors = targets[:, left] - targets[:, right]
    shoulder_widths = np.linalg.norm(shoulder_vectors, axis=1)
    if np.any(shoulder_widths <= np.finfo(np.float64).eps):
        raise ValueError("shoulder targets must have positive 3-D separation")
    projection_ratio = (
        np.abs(shoulder_vectors[:, horizontal_axis]) / shoulder_widths
    )
    fitted_widths = np.linalg.norm(fitted[:, left] - fitted[:, right], axis=1)
    anthropometric_breadth = float(np.median(fitted_widths))
    if not np.isfinite(anthropometric_breadth) or anthropometric_breadth <= 0.0:
        raise ValueError("fitted anthropometric shoulder breadth must be positive")
    bbox_width = np.ptp(targets[:, :, horizontal_axis], axis=1)
    return {
        "shoulder_projection_ratio": projection_ratio.astype(np.float64),
        "bbox_width_to_shoulder_breadth": (
            bbox_width / anthropometric_breadth
        ).astype(np.float64),
        "anthropometric_shoulder_breadth": anthropometric_breadth,
    }


def _source_capture_times(
    dataset: SkeletonDataset,
    sequence_id: str,
    frames: list[SkeletonFrame],
    frame_positions: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Map selected frames to seconds from the start of the source recording."""

    frame_rate = dataset.profile.dataset.frame_rate
    if frame_rate is None or frame_rate <= 0.0:
        raise ValueError("dataset.frame_rate is required for source timing")
    all_ids = dataset.frame_ids(sequence_id)
    try:
        numeric_ids = np.asarray([float(frame_id) for frame_id in all_ids])
    except ValueError:
        return np.asarray(frame_positions, dtype=np.float64) / float(frame_rate)
    if len(numeric_ids) < 2:
        return np.zeros(len(frames), dtype=np.float64)
    deltas = np.diff(numeric_ids)
    if np.any(deltas <= 0.0):
        raise ValueError("source frame IDs must be strictly increasing")
    nominal_delta = float(np.median(deltas))
    selected_numeric = np.asarray([float(frame.frame_id) for frame in frames])
    return (
        (selected_numeric - numeric_ids[0])
        / nominal_delta
        / float(frame_rate)
    )


def _valid_frame_runs(
    rejected_mask: NDArray[np.bool_],
    gap_after_indices: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Return half-open accepted runs split at rejected frames and source gaps."""

    rejected = np.asarray(rejected_mask, dtype=bool).reshape(-1)
    gap_after = set(gap_after_indices)
    invalid_gaps = sorted(index for index in gap_after if not 0 <= index < len(rejected) - 1)
    if invalid_gaps:
        raise ValueError(f"source-gap indices are out of range: {invalid_gaps}")
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_rejected in enumerate(rejected):
        if is_rejected:
            if start is not None:
                runs.append((start, index))
                start = None
            continue
        if start is None:
            start = index
        if index in gap_after or index == len(rejected) - 1:
            runs.append((start, index + 1))
            start = None
    return runs


def _segmented_pose_manifest(
    profile: SkeletonProfile,
    sequence_id: str,
    frames: list[SkeletonFrame],
    frame_positions: NDArray[np.int64],
    sampling_stride: int,
    preliminary: PoseFitResult,
    segments: tuple[PoseFitSegment, ...],
    rejected: tuple[RejectedPoseFrame, ...],
    gap_after: tuple[int, ...],
    frame_times: NDArray[np.float64],
    normalized_deltas: NDArray[np.float64],
    source_capture_times: NDArray[np.float64],
    side_geometry: dict[str, NDArray[np.float64] | float] | None,
) -> dict[str, object]:
    """Build the auditable parent-to-AMASS-segment mapping sidecar."""

    output_root = None
    if segments:
        first_parent = segments[0].output_path.parent
        output_root = (
            first_parent.parent
            if first_parent.name.startswith("segment_")
            else first_parent
        )
    diagnosed = []
    for frame_index, frame_id, reason in zip(
        preliminary.bad_frame_indices,
        preliminary.bad_frame_ids,
        preliminary.bad_frame_reasons,
        strict=True,
    ):
        selected_index = int(frame_index)
        diagnosed.append(
            {
                "selected_index": selected_index,
                "dataset_index": int(frame_positions[selected_index]),
                "frame_id": str(frame_id),
                "source_frame_id": frames[selected_index].source_frame_id or "",
                "reason": str(reason),
            }
        )
    segment_records = []
    for segment in segments:
        start = segment.selected_start_index
        stop = segment.selected_stop_index
        relative_path = (
            str(segment.output_path.relative_to(output_root))
            if output_root is not None
            else str(segment.output_path)
        )
        segment_records.append(
            {
                "segment_index": segment.segment_index,
                "segment_id": f"{sequence_id}_segment_{segment.segment_index:03d}",
                "sequence_id": segment.result.source_sequence_id,
                "output_path": relative_path,
                "selected_start_index": start,
                "selected_stop_index_exclusive": stop,
                "dataset_start_index": segment.dataset_start_index,
                "dataset_end_index": segment.dataset_end_index,
                "frame_id_start": frames[start].frame_id,
                "frame_id_end": frames[stop - 1].frame_id,
                "source_frame_id_start": frames[start].source_frame_id or "",
                "source_frame_id_end": frames[stop - 1].source_frame_id or "",
                "parent_time_start_seconds": float(source_capture_times[start]),
                "parent_time_end_seconds": float(source_capture_times[stop - 1]),
                "frames": stop - start,
                "mocap_framerate": segment.result.mocap_framerate,
                "duration_seconds": (stop - start) / float(segment.result.mocap_framerate),
            }
        )
    gap_records = [
        {
            "after_selected_index": index,
            "before_selected_index": index + 1,
            "from_frame_id": frames[index].frame_id,
            "to_frame_id": frames[index + 1].frame_id,
            "source_frame_delta": float(frame_times[index + 1] - frame_times[index]),
            "normalized_gap": float(normalized_deltas[index]),
        }
        for index in gap_after
    ]
    analysis = profile.pose_analysis
    return {
        "schema": "sparse2smpl.segmented_pose_manifest.v1",
        "profile": profile.name,
        "parent_sequence_id": sequence_id,
        "subject_id": preliminary.subject_id,
        "input_frame_count": len(frames),
        "source_sampling_stride": sampling_stride,
        "source_mocap_framerate": profile.dataset.frame_rate,
        "output_mocap_framerate": preliminary.mocap_framerate,
        "timing_policy": (
            "one zero-based uniform AMASS timeline per contiguous valid run; "
            "no interpolation or time compression across rejected frames or source gaps"
        ),
        "pose_analysis": {
            "enabled": analysis.enabled,
            "side_swap_detection": analysis.side_swap_detection,
            "camera_horizontal_axis": analysis.camera_horizontal_axis,
            "max_shoulder_projection_ratio": (
                analysis.side_profile_max_shoulder_projection_ratio
            ),
            "bbox_width_ratio_support_threshold": (
                analysis.side_profile_bbox_width_ratio
            ),
            "vposer_energy_improvement_margin": (
                analysis.side_swap_vposer_energy_margin
            ),
            "anthropometric_shoulder_breadth": (
                None
                if side_geometry is None
                else float(side_geometry["anthropometric_shoulder_breadth"])
            ),
        },
        "segments": segment_records,
        "rejected_frames": [
            {
                "selected_index": item.selected_index,
                "dataset_index": item.dataset_index,
                "frame_id": item.frame_id,
                "source_frame_id": item.source_frame_id,
                "reason": item.reason,
                "vposer_energy_original": item.vposer_energy_original,
                "vposer_energy_swapped": item.vposer_energy_swapped,
                "vposer_energy_improvement": item.vposer_energy_improvement,
                "shoulder_projection_ratio": item.shoulder_projection_ratio,
                "bbox_width_to_shoulder_breadth": (
                    item.bbox_width_to_shoulder_breadth
                ),
            }
            for item in rejected
        ],
        "source_gap_breaks": gap_records,
        "diagnosed_input_frames": diagnosed,
    }


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Atomically replace a JSON sidecar after its full contents are written."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _profile_side_target_pairs(
    profile: SkeletonProfile,
) -> tuple[tuple[int, int], ...]:
    """Infer anatomical target pairs from their declared SMPL correspondences."""

    target_by_smpl_index: dict[int, int] = {}
    for target_index, target in enumerate(profile.targets):
        operation = target.smpl
        if operation.kind != "joint" or operation.joint is None:
            continue
        smpl_index = SMPL_JOINT_INDEX.get(operation.joint)
        if smpl_index is not None:
            target_by_smpl_index[smpl_index] = target_index
    return tuple(
        (target_by_smpl_index[left], target_by_smpl_index[right])
        for left, right in _SMPL_SIDE_INDEX_PAIRS
        if left in target_by_smpl_index and right in target_by_smpl_index
    )


def _side_swap_likelihood_mask(
    original_energy: NDArray[np.float64],
    swapped_energy: NDArray[np.float64],
    *,
    margin: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Flag frames whose L/R counterfactual materially improves VPoser energy."""

    original = np.asarray(original_energy, dtype=np.float64).reshape(-1)
    swapped = np.asarray(swapped_energy, dtype=np.float64).reshape(-1)
    if original.shape != swapped.shape:
        raise ValueError("original and swapped VPoser energies must have equal shape")
    if not np.all(np.isfinite(original)) or not np.all(np.isfinite(swapped)):
        raise ValueError("VPoser energies must be finite")
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError("side-swap VPoser energy margin must be non-negative")
    improvement = original - swapped
    return improvement > margin, improvement


def _merge_frame_diagnosis(
    diagnoses: list[tuple[SkeletonFrame, str]],
    frame: SkeletonFrame,
    reason: str,
) -> None:
    """Append one diagnosis or merge it into the same output frame entry."""

    for index, (existing_frame, existing_reason) in enumerate(diagnoses):
        if existing_frame.frame_id == frame.frame_id:
            diagnoses[index] = (existing_frame, f"{existing_reason}; {reason}")
            return
    diagnoses.append((frame, reason))


def _rotation_continuity_metrics(
    root_matrices: NDArray[np.float64],
    body_matrices: NDArray[np.float64],
    transition_reliability: NDArray[np.float32],
) -> dict[str, float]:
    """Summarize geodesic rotation steps, separating declared source gaps."""

    all_matrices = np.concatenate([root_matrices[:, None], body_matrices], axis=1)
    if len(all_matrices) < 2:
        return {
            "max_rotation_step_degrees": 0.0,
            "max_rotation_step_degrees_within_segments": 0.0,
            "rotation_steps_over_90_within_segments": 0.0,
        }
    relative = np.swapaxes(all_matrices[:-1], -1, -2) @ all_matrices[1:]
    cosine = np.clip(
        (np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5,
        -1.0,
        1.0,
    )
    steps = np.degrees(np.arccos(cosine))
    within = np.asarray(transition_reliability, dtype=bool)
    if within.shape != (len(all_matrices) - 1,):
        raise ValueError("transition reliability must contain T-1 values")
    within_steps = steps[within]
    return {
        "max_rotation_step_degrees": float(np.max(steps)),
        "max_rotation_step_degrees_within_segments": (
            float(np.max(within_steps)) if within_steps.size else 0.0
        ),
        "rotation_steps_over_90_within_segments": float(
            np.count_nonzero(within_steps > 90.0)
        ),
    }


def fit_profile_sequence(
    profile,
    dataset: SkeletonDataset,
    sequence_id: str,
    *,
    model_root: str | Path,
    vposer_checkpoint: str | Path,
    output_dir: str | Path,
    shape_path: str | Path | None = None,
    genders=("neutral", "male", "female"),
    shape_iterations: int | None = None,
    pose_iterations: int | None = None,
    max_frames: int | None = None,
    device: str = "cpu",
    progress: ProgressCallback | None = None,
) -> tuple[ShapeFitResult, PoseFitResult, Path]:
    """Fit shape if needed, then fit one sequence and save output."""
    shape_iterations = profile.fit_defaults.shape_iterations if shape_iterations is None else shape_iterations
    pose_iterations = profile.fit_defaults.pose_iterations if pose_iterations is None else pose_iterations
    # A provided shape is reused verbatim; otherwise this sequence supplies the
    # observations for a new subject-level shape artifact.
    if shape_path is None:
        shape_result = fit_profile_shape(
            dataset,
            (sequence_id,),
            model_root=model_root,
            genders=genders,
            iterations=shape_iterations,
            device=device,
            progress=progress,
        )
    else:
        from .pose_fit import load_shape_npz

        betas, gender = load_shape_npz(shape_path)
        shape_result = ShapeFitResult(
            betas=betas,
            gender=gender,
            source_sequences=(sequence_id,),
            limb_length_observations=summarize_profile_limb_lengths(dataset, (sequence_id,)),
            fitted_limb_lengths={},
            fit_metrics={"loaded_shape": str(shape_path), "profile": profile.name},
        )
    pose_result = fit_profile_pose(
        dataset,
        sequence_id,
        betas=shape_result.betas,
        gender=shape_result.gender,
        model_root=model_root,
        vposer_checkpoint=vposer_checkpoint,
        max_frames=max_frames,
        iterations=pose_iterations,
        device=device,
        progress=progress,
    )
    out_dir = Path(output_dir) / f"seq_{sequence_id}"
    output_path = out_dir / "fit.npz"
    save_pose_result(pose_result, output_path)
    if shape_path is None:
        save_shape_result(shape_result, out_dir / "shape.npz")
    return shape_result, pose_result, output_path


def fit_profile_sequence_segments(
    profile: SkeletonProfile,
    dataset: SkeletonDataset,
    sequence_id: str,
    *,
    model_root: str | Path,
    vposer_checkpoint: str | Path,
    output_dir: str | Path,
    shape_path: str | Path | None = None,
    genders=("neutral", "male", "female"),
    shape_iterations: int | None = None,
    pose_iterations: int | None = None,
    max_frames: int | None = None,
    device: str = "cpu",
    progress: ProgressCallback | None = None,
) -> tuple[ShapeFitResult, SegmentedPoseFitResult]:
    """Fit or load shape, then emit contiguous AMASS-compatible pose clips."""

    resolved_shape_iterations = (
        profile.fit_defaults.shape_iterations
        if shape_iterations is None
        else shape_iterations
    )
    resolved_pose_iterations = (
        profile.fit_defaults.pose_iterations
        if pose_iterations is None
        else pose_iterations
    )
    if shape_path is None:
        shape_result = fit_profile_shape(
            dataset,
            (sequence_id,),
            model_root=model_root,
            genders=genders,
            iterations=resolved_shape_iterations,
            device=device,
            progress=progress,
        )
    else:
        from .pose_fit import load_shape_npz

        betas, gender = load_shape_npz(shape_path)
        shape_result = ShapeFitResult(
            betas=betas,
            gender=gender,
            source_sequences=(sequence_id,),
            limb_length_observations=summarize_profile_limb_lengths(
                dataset,
                (sequence_id,),
            ),
            fitted_limb_lengths={},
            fit_metrics={"loaded_shape": str(shape_path), "profile": profile.name},
        )
    segmented = fit_profile_pose_segments(
        dataset,
        sequence_id,
        betas=shape_result.betas,
        gender=shape_result.gender,
        output_dir=output_dir,
        model_root=model_root,
        vposer_checkpoint=vposer_checkpoint,
        max_frames=max_frames,
        iterations=resolved_pose_iterations,
        device=device,
        progress=progress,
    )
    if shape_path is None:
        save_shape_result(
            shape_result,
            Path(output_dir) / f"seq_{sequence_id}" / "shape.npz",
        )
    return shape_result, segmented


def summarize_profile_limb_lengths(
    dataset: SkeletonDataset,
    sequence_ids: tuple[str, ...],
) -> LimbLengthSummary:
    """Summarize profile-defined shape limbs across selected subject sequences.

    Returns robust medians and median absolute deviations, conventional means,
    and the exact frames selected by the profile's shape-frame policy.
    """

    profile = dataset.profile
    selected_frames = _select_shape_frames(dataset, sequence_ids)
    frames = [evaluate_source_targets(profile, frame.source_joints) for frame in selected_frames]
    if not frames:
        raise ValueError(f"no frames found for sequences {sequence_ids}")
    names, matrix = _profile_limb_length_matrix(profile, frames, profile.shape_limb_edges)
    # Median and MAD resist transient annotation errors better than a mean/std
    # pair while the mean remains useful as descriptive output.
    med = np.median(matrix, axis=0)
    mean = np.mean(matrix, axis=0)
    mad = np.median(np.abs(matrix - med[None, :]), axis=0)
    return LimbLengthSummary(
        count=len(frames),
        median=dict(zip(names, med.astype(float), strict=True)),
        mean=dict(zip(names, mean.astype(float), strict=True)),
        mad=dict(zip(names, mad.astype(float), strict=True)),
        frame_ids=tuple(f"{frame.sequence_id}:{frame.frame_id}" for frame in selected_frames),
        selection_mode=profile.shape_frame_selection.mode,
    )


def _select_shape_frames(dataset: SkeletonDataset, sequence_ids: tuple[str, ...]) -> list[SkeletonFrame]:
    frames = list(dataset.iter_frames(sequence_ids))
    selection = dataset.profile.shape_frame_selection
    if selection.mode == "all":
        return _limit_shape_frames(frames, selection.max_frames)
    if selection.mode == "frame_ids":
        wanted = {
            sequence_id: set(frame_ids)
            for sequence_id, frame_ids in selection.frames.items()
            if sequence_id in set(sequence_ids)
        }
        selected = [
            frame
            for frame in frames
            if frame.sequence_id in wanted and frame.frame_id in wanted[frame.sequence_id]
        ]
        missing = [
            f"{sequence_id}:{frame_id}"
            for sequence_id, frame_ids in wanted.items()
            for frame_id in frame_ids
            if all(frame.sequence_id != sequence_id or frame.frame_id != frame_id for frame in selected)
        ]
        if missing:
            raise ValueError(f"shape_frame_selection references missing frames {missing}")
        return _limit_shape_frames(selected, selection.max_frames)
    if selection.mode == "neutral_pose":
        # Lower scores are closer to the profile's reviewed neutral joint-angle
        # targets and therefore less affected by articulation-dependent lengths.
        scored = [(_neutral_pose_score(dataset.profile, frame), frame) for frame in frames]
        scored.sort(key=lambda item: (item[0], item[1].sequence_id, item[1].frame_id))
        return [frame for _, frame in scored[: selection.max_frames]]
    raise ValueError(f"unsupported shape frame selection mode {selection.mode!r}")


def _limit_shape_frames(frames: list[SkeletonFrame], max_frames: int | None) -> list[SkeletonFrame]:
    if max_frames is None:
        return frames
    return frames[:max_frames]


def _neutral_pose_score(profile: SkeletonProfile, frame: SkeletonFrame) -> float:
    targets = evaluate_source_targets(profile, frame.source_joints)
    target_index = profile.target_index
    score = 0.0
    for term in profile.shape_frame_selection.angle_terms:
        first_name, center_name, second_name = term.joints
        first = targets[target_index[first_name]]
        center = targets[target_index[center_name]]
        second = targets[target_index[second_name]]
        angle = _joint_angle_degrees(first - center, second - center)
        score += term.weight * abs(angle - term.degrees)
    return float(score)


def _joint_angle_degrees(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if first_norm < 1e-8 or second_norm < 1e-8:
        return 1.0e6
    cosine = float(np.dot(first, second) / (first_norm * second_norm))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _fit_profile_gender(
    profile: SkeletonProfile,
    observations: LimbLengthSummary,
    sequence_ids: tuple[str, ...],
    *,
    model_root: Path,
    gender: str,
    num_betas: int,
    iterations: int,
    beta_l2: float,
    lr: float,
    device: str,
    progress: ProgressCallback | None,
) -> ShapeFitResult:
    import torch
    import smplx

    model = smplx.create(
        str(model_root),
        model_type="smpl",
        gender=gender,
        ext="pkl",
        batch_size=1,
        num_betas=num_betas,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    limb_names = [edge[0] for edge in profile.shape_limb_edges]
    target_values = np.asarray([observations.median[name] for name in limb_names], dtype=np.float32)
    if not np.all(np.isfinite(target_values)):
        raise ValueError("shape limb observations contain non-finite values")
    target = torch.as_tensor(target_values, dtype=torch.float32, device=device)
    # Optimize from the mean body and keep all model parameters frozen; only the
    # ten subject shape coefficients are trainable.
    betas = torch.zeros((1, num_betas), dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([betas], lr=lr)
    last_loss = None
    progress_label = f"shape fit ({gender})"
    if progress is not None:
        progress(progress_label, 0, iterations, None)
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad()
        predicted = _profile_smpl_limb_lengths_torch(model, profile, betas)
        data_loss = torch.nn.functional.huber_loss(predicted, target, delta=0.03, reduction="mean")
        # A modest bilateral prior stabilizes sparse/noisy observations without
        # forcing the target measurements themselves to be exactly symmetric.
        symmetry_loss = _profile_symmetry_loss_torch(predicted, limb_names, profile.symmetric_limb_pairs)
        prior_loss = torch.mean(betas.square())
        loss = data_loss + 0.15 * symmetry_loss + beta_l2 * prior_loss
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("shape optimization produced a non-finite loss")
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            betas.clamp_(-4.0, 4.0)
            if not bool(torch.all(torch.isfinite(betas))):
                raise FloatingPointError("shape optimization produced non-finite betas")
        last_loss = float(loss.detach().cpu())
        if progress is not None:
            progress(
                progress_label,
                iteration,
                iterations,
                f"loss={last_loss:.6g}",
            )

    with torch.no_grad():
        fitted_values = _profile_smpl_limb_lengths_torch(model, profile, betas).detach().cpu().numpy()
        if not np.all(np.isfinite(fitted_values)):
            raise FloatingPointError("shape optimization produced non-finite limb lengths")
        fitted = dict(zip(limb_names, fitted_values.astype(float), strict=True))
        residuals = fitted_values.astype(np.float64) - target_values.astype(np.float64)
        metrics: dict[str, float] = {
            "loss": float(last_loss if last_loss is not None else np.nan),
            "mean_abs_limb_error": float(np.mean(np.abs(residuals))),
            "max_abs_limb_error": float(np.max(np.abs(residuals))),
            "beta_l2": float(np.mean(betas.detach().cpu().numpy() ** 2)),
            "profile": profile.name,
        }
        for name, residual in zip(limb_names, residuals, strict=True):
            metrics[f"residual_{name}"] = float(residual)

    return ShapeFitResult(
        betas=betas.detach().cpu().numpy()[0].astype(np.float64),
        gender=gender,
        source_sequences=tuple(sequence_ids),
        limb_length_observations=observations,
        fitted_limb_lengths=fitted,
        fit_metrics=metrics,
    )


def _profile_smpl_limb_lengths_torch(model, profile: SkeletonProfile, betas):
    import torch

    batch_size = betas.shape[0]
    zeros3 = torch.zeros((batch_size, 3), dtype=betas.dtype, device=betas.device)
    zeros69 = torch.zeros((batch_size, 69), dtype=betas.dtype, device=betas.device)
    output = model(betas=betas, body_pose=zeros69, global_orient=zeros3, transl=zeros3)
    targets = evaluate_smpl_targets_torch(profile, output.joints, output.vertices)
    lengths = []
    index = profile.target_index
    for _, start_name, end_name in profile.shape_limb_edges:
        start = targets[:, index[start_name]]
        end = targets[:, index[end_name]]
        lengths.append(torch.linalg.norm(end - start, dim=-1))
    return torch.stack(lengths, dim=-1)[0]


def _profile_symmetry_loss_torch(predicted, limb_names: list[str], symmetric_pairs):
    import torch

    if not symmetric_pairs:
        return predicted.square().sum() * 0.0
    values = {name: predicted[idx] for idx, name in enumerate(limb_names)}
    losses = [(values[left] - values[right]).square() for left, right in symmetric_pairs]
    return torch.mean(torch.stack(losses))


def _diagnose_profile_limb_outliers(
    profile: SkeletonProfile,
    frames: list[SkeletonFrame],
) -> list[tuple[SkeletonFrame, str]]:
    """Return source limb-length diagnoses without changing frame alignment."""

    target_frames = np.stack(
        [evaluate_source_targets(profile, frame.source_joints) for frame in frames],
        axis=0,
    )
    bad_frames, _, _ = _profile_limb_outlier_analysis(
        profile,
        frames,
        target_frames,
    )
    return bad_frames


def _empty_robust_metrics(profile: SkeletonProfile) -> dict[str, float]:
    return {
        "robust_detected_outlier_frames": 0.0,
        "robust_downweighted_frames": 0.0,
        "robust_downweighted_targets": 0.0,
        "robust_persistent_outlier_frames": 0.0,
        "robust_persistent_outlier_observations": 0.0,
        "robust_isolated_target_weight": float(
            profile.robust_fitting.isolated_target_weight
        ),
        "robust_max_downweighted_run": float(
            profile.robust_fitting.max_downweighted_run
        ),
    }


def _profile_limb_outlier_analysis(
    profile: SkeletonProfile,
    frames: list[SkeletonFrame],
    target_frames: NDArray[np.float64],
) -> tuple[list[tuple[SkeletonFrame, str]], NDArray[np.float64], dict[str, float]]:
    """Diagnose limb outliers and weight only short isolated target runs.

    Persistent bad runs retain full positional weight: the fitter must not
    fabricate a long motion interval by interpolation. Every detected frame is
    still returned for provenance regardless of whether it was downweighted.
    """

    target_values = np.asarray(target_frames, dtype=np.float64)
    expected_shape = (len(frames), len(profile.target_names), 3)
    if target_values.shape != expected_shape:
        raise ValueError(
            f"profile target frames must have shape {expected_shape}, got {target_values.shape}"
        )
    reliability = np.ones(target_values.shape[:2], dtype=np.float64)
    empty_metrics = _empty_robust_metrics(profile)
    if len(frames) < 3:
        return [], reliability, empty_metrics
    target_names = set(profile.target_names)
    diagnostic_edges = tuple(
        edge for edge in profile.source_edges if edge[1] in target_names and edge[2] in target_names
    )
    names, lengths = _profile_limb_length_matrix(
        profile,
        list(target_values),
        diagnostic_edges,
    )
    use_indices = [idx for idx, name in enumerate(names) if name not in profile.bad_frame_limb_bounds.exclude]
    if not use_indices:
        return [], reliability, empty_metrics
    checked = lengths[:, use_indices]
    # Compare each limb with its sequence median as a dimensionless ratio so one
    # bounds policy can cover limbs of very different physical lengths.
    medians = np.median(checked, axis=0)
    safe_medians = np.maximum(medians, 1e-8)
    ratios = checked / safe_medians[None, :]
    lower = np.asarray([_limb_bounds(profile, names[idx])[0] for idx in use_indices], dtype=np.float64)
    upper = np.asarray([_limb_bounds(profile, names[idx])[1] for idx in use_indices], dtype=np.float64)
    bad = (ratios < lower[None, :]) | (ratios > upper[None, :])
    eligible = np.zeros_like(bad)
    for local_idx in range(bad.shape[1]):
        eligible[:, local_idx] = _short_true_runs(
            bad[:, local_idx],
            max_run=profile.robust_fitting.max_downweighted_run,
        )
        limb_index = use_indices[local_idx]
        _, start_name, end_name = diagnostic_edges[limb_index]
        for frame_idx in np.flatnonzero(eligible[:, local_idx]):
            for target_name in (start_name, end_name):
                target_idx = profile.target_index[target_name]
                reliability[int(frame_idx), target_idx] = min(
                    reliability[int(frame_idx), target_idx],
                    profile.robust_fitting.isolated_target_weight,
                )
    persistent = bad & ~eligible
    bad_frames = []
    for frame_idx, frame in enumerate(frames):
        bad_limb_indices = np.flatnonzero(bad[frame_idx])
        if len(bad_limb_indices) == 0:
            continue
        parts = []
        for local_idx in bad_limb_indices:
            limb_index = use_indices[int(local_idx)]
            parts.append(
                f"{names[limb_index]}={lengths[frame_idx, limb_index]:.3f}"
                f"/median={safe_medians[local_idx]:.3f}"
                f"(ratio={ratios[frame_idx, local_idx]:.2f})"
            )
        has_downweighted = bool(np.any(eligible[frame_idx]))
        has_persistent = bool(np.any(persistent[frame_idx]))
        if has_downweighted and has_persistent:
            policy = "mixed_isolated_downweighted_and_persistent_unmodified"
        elif has_downweighted:
            policy = "isolated_downweighted"
        else:
            policy = "persistent_unmodified"
        parts.append(f"robust_policy={policy}")
        bad_frames.append((frame, "; ".join(parts)))
    downweighted_targets = reliability < 1.0
    metrics = {
        "robust_detected_outlier_frames": float(np.count_nonzero(np.any(bad, axis=1))),
        "robust_downweighted_frames": float(
            np.count_nonzero(np.any(downweighted_targets, axis=1))
        ),
        "robust_downweighted_targets": float(np.count_nonzero(downweighted_targets)),
        "robust_persistent_outlier_frames": float(
            np.count_nonzero(np.any(persistent, axis=1))
        ),
        "robust_persistent_outlier_observations": float(np.count_nonzero(persistent)),
        "robust_isolated_target_weight": float(
            profile.robust_fitting.isolated_target_weight
        ),
        "robust_max_downweighted_run": float(
            profile.robust_fitting.max_downweighted_run
        ),
    }
    return bad_frames, reliability, metrics


def _short_true_runs(mask: NDArray[np.bool_], *, max_run: int) -> NDArray[np.bool_]:
    """Select true runs no longer than ``max_run`` without filling long runs."""

    values = np.asarray(mask, dtype=bool).reshape(-1)
    selected = np.zeros_like(values)
    if max_run <= 0 or not np.any(values):
        return selected
    changes = np.diff(np.pad(values.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    for start, end in zip(starts, ends, strict=True):
        if int(end - start) <= max_run:
            selected[start:end] = True
    return selected


def _profile_limb_length_matrix(
    profile: SkeletonProfile,
    frames: list[NDArray[np.float64]],
    edges: tuple[tuple[str, str, str], ...],
) -> tuple[list[str], NDArray[np.float64]]:
    names = [edge[0] for edge in edges]
    target_index = profile.target_index
    values = np.empty((len(frames), len(names)), dtype=np.float64)
    for row, joints in enumerate(frames):
        for col, (_, start, end) in enumerate(edges):
            values[row, col] = float(np.linalg.norm(joints[target_index[end]] - joints[target_index[start]]))
    return names, values


def _limb_bounds(profile: SkeletonProfile, limb_name: str) -> tuple[float, float]:
    return profile.bad_frame_limb_bounds.limbs.get(limb_name, profile.bad_frame_limb_bounds.default)


def _select_profile_frames(
    dataset: SkeletonDataset,
    sequence_id: str,
    *,
    frame_ids: list[str] | None,
    max_frames: int | None,
) -> list[SkeletonFrame]:
    if frame_ids is None:
        selected = list(dataset.iter_frames((sequence_id,)))
    else:
        selected = [dataset.get_frame(sequence_id, frame_id) for frame_id in frame_ids]
    if max_frames is not None:
        selected = selected[:max_frames]
    return selected


def _selected_frame_positions(
    dataset: SkeletonDataset,
    sequence_id: str,
    frames: list[SkeletonFrame],
) -> tuple[NDArray[np.int64], int]:
    """Return source ordinals and the uniform sampling stride of a selection."""

    all_frame_ids = dataset.frame_ids(sequence_id)
    if len(set(all_frame_ids)) != len(all_frame_ids):
        raise ValueError(f"sequence {sequence_id!r} contains duplicate frame IDs")
    positions_by_id = {frame_id: index for index, frame_id in enumerate(all_frame_ids)}
    positions = np.asarray(
        [positions_by_id[frame.frame_id] for frame in frames],
        dtype=np.int64,
    )
    if len(positions) < 2:
        return positions, 1
    # Source ordinals, not potentially sparse numeric frame labels, determine the
    # sampling stride used to adjust output cadence.
    deltas = np.diff(positions)
    if np.any(deltas <= 0):
        raise ValueError("selected frames must follow source sequence order without duplicates")
    if not np.all(deltas == deltas[0]):
        raise ValueError(
            "selected frames must use a uniform source-position stride for AMASS timing"
        )
    return positions, int(deltas[0])


def _frame_times(frames: list[SkeletonFrame]) -> NDArray[np.float64]:
    times = []
    for index, frame in enumerate(frames):
        try:
            times.append(float(frame.frame_id))
        except ValueError:
            times.append(float(index))
    output = np.asarray(times, dtype=np.float64)
    if len(output) > 1 and np.any(np.diff(output) <= 0.0):
        raise ValueError("selected frame IDs must be strictly increasing")
    return output


def _serialized_pose_times(
    frame_count: int,
    frame_rate: float | None,
) -> NDArray[np.float64]:
    """Build seconds for a uniformly sampled fitted sequence."""
    if frame_rate is None:
        raise ValueError("dataset.frame_rate is required for AMASS-compatible output")
    rate = _require_positive_float(frame_rate, "dataset frame rate")
    # The final timestamp is (T-1)/fps; clip duration T/fps is added by the AMASS
    # serializer as ``mocap_time_length``.
    return np.arange(frame_count, dtype=np.float64) / rate


def _require_positive_int(value: int, label: str) -> int:
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{label} must be positive")
    return normalized


def _require_positive_float(value: float, label: str) -> float:
    normalized = float(value)
    if not np.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{label} must be positive and finite")
    return normalized


def _require_nonnegative_float(value: float, label: str) -> float:
    normalized = float(value)
    if not np.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{label} must be non-negative and finite")
    return normalized


def _normalized_time_deltas(frame_times: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(frame_times) < 2:
        return np.empty((0,), dtype=np.float64)
    deltas = np.diff(frame_times)
    positive = deltas[deltas > 0]
    if len(positive) == 0:
        return np.ones_like(deltas, dtype=np.float64)
    median = float(np.median(positive))
    if median < 1e-8:
        median = 1.0
    return np.maximum(deltas / median, 1e-3).astype(np.float64)


def _zero_body_pose_mats(batch_size: int, *, device: str):
    import torch

    return torch.eye(3, dtype=torch.float32, device=device).view(1, 1, 3, 3).repeat(batch_size, 23, 1, 1)


def _profile_fixed_joint_loss(body_pose, fixed_smpl_joint_indices: tuple[int, ...]):
    import torch

    if not fixed_smpl_joint_indices:
        return body_pose.square().sum() * 0.0
    identity = torch.eye(3, dtype=body_pose.dtype, device=body_pose.device)
    losses = []
    for joint_index in fixed_smpl_joint_indices:
        if joint_index == 0:
            continue
        body_pose_index = joint_index - 1
        if 0 <= body_pose_index < body_pose.shape[1]:
            losses.append((body_pose[:, body_pose_index] - identity).square().mean())
    if not losses:
        return body_pose.square().sum() * 0.0
    return torch.mean(torch.stack(losses))


def _profile_vector_alignment_loss(
    profile: SkeletonProfile,
    fitted,
    target,
    target_reliability=None,
):
    import torch
    from torch.nn import functional as F

    if not profile.vector_alignments:
        return fitted.square().sum() * 0.0

    target_index = profile.target_index
    losses = []
    # Direction-only terms complement positional keypoints for distal segments
    # whose endpoint locations alone weakly constrain twist/orientation.
    for alignment in profile.vector_alignments:
        start = target_index[alignment.start]
        end = target_index[alignment.end]
        fitted_vec = F.normalize(fitted[:, end] - fitted[:, start], dim=-1)
        target_vec = F.normalize(target[:, end] - target[:, start], dim=-1)
        dot = torch.sum(fitted_vec * target_vec, dim=-1).clamp(-1.0, 1.0)
        per_frame = (1.0 - dot).square()
        if target_reliability is None:
            alignment_loss = per_frame.mean()
        else:
            frame_weights = torch.minimum(
                target_reliability[:, start],
                target_reliability[:, end],
            )
            alignment_loss = torch.sum(per_frame * frame_weights) / torch.clamp(
                torch.sum(frame_weights),
                min=torch.finfo(per_frame.dtype).eps,
            )
        losses.append(float(alignment.weight) * alignment_loss)
    return torch.mean(torch.stack(losses))
