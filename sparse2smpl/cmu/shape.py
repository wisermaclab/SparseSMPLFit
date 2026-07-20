# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""ASF-length initialization of the existing reusable SMPL shape artifact."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..limbs import LimbLengthSummary
from ..models import load_smpl_model
from ..progress import ProgressCallback
from ..shape_fit import ShapeFitResult
from .markers import MarkerLayoutUnavailable, resolve_marker_vertices
from .profile import CMUProfile, SMPL_JOINT_INDEX
from .retarget import _root_positions, retarget_to_smpl
from .types import AMCMotion, ASFSkeleton, C3DTrajectories


def fit_shape_from_asf(
    skeleton: ASFSkeleton,
    profile: CMUProfile,
    *,
    gender: str,
    model_root: str | Path = "models/smpl_models",
    num_betas: int = 10,
    iterations: int = 300,
    beta_l2: float = 1e-3,
    lr: float = 0.04,
    device: str = "cpu",
    progress: ProgressCallback | None = None,
) -> ShapeFitResult:
    """Fit shared SMPL betas to reviewed ASF-to-SMPL limb-length mappings."""
    import torch

    if iterations <= 0:
        raise ValueError("shape iterations must be positive")
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError("shape learning rate must be positive and finite")
    if not np.isfinite(beta_l2) or beta_l2 < 0.0:
        raise ValueError("shape beta L2 weight must be non-negative and finite")
    if num_betas != 10:
        raise ValueError("base-SMPL AMASS output requires exactly ten betas")
    # Each reviewed limb may span several ASF bones but maps to one measurable
    # base-SMPL joint-to-joint distance.
    bones = skeleton.bone_by_name
    observed: dict[str, float] = {}
    for limb in profile.shape_limbs:
        missing = [name for name in limb.source_bones if name not in bones]
        if missing:
            raise ValueError(f"shape limb {limb.name!r} references unknown ASF bones {missing}")
        observed[limb.name] = float(sum(bones[name].length for name in limb.source_bones))

    model = load_smpl_model(
        model_root,
        gender=gender,
        batch_size=1,
        num_betas=num_betas,
        device=device,
    )
    target_values = np.asarray([observed[limb.name] for limb in profile.shape_limbs], dtype=np.float32)
    if not np.all(np.isfinite(target_values)):
        raise ValueError("ASF shape targets contain non-finite values")
    target = torch.as_tensor(target_values, dtype=torch.float32, device=device)
    # Start from the model mean shape and optimize only subject-level betas.
    betas = torch.zeros((1, num_betas), dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([betas], lr=lr)
    loss_value: float | None = None
    progress_label = f"shape fit ({gender})"
    if progress is not None:
        progress(progress_label, 0, iterations, None)
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad()
        predicted = _smpl_limb_lengths(model, profile, betas)
        # Huber loss limits the effect of an imperfect ASF-to-SMPL anatomical
        # correspondence while remaining quadratic for small metric errors.
        data_loss = torch.nn.functional.huber_loss(predicted, target, delta=0.03, reduction="mean")
        prior_loss = torch.mean(betas.square())
        loss = data_loss + beta_l2 * prior_loss
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("shape optimization produced a non-finite loss")
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            # Keep optimization within a conservative region of the SMPL shape
            # space where the linear blend-shape model remains plausible.
            betas.clamp_(-4.0, 4.0)
            if not bool(torch.all(torch.isfinite(betas))):
                raise FloatingPointError("shape optimization produced non-finite betas")
        loss_value = float(loss.detach().cpu())
        if progress is not None:
            progress(
                progress_label,
                iteration,
                iterations,
                f"loss={loss_value:.6g}",
            )

    with torch.no_grad():
        fitted_values = _smpl_limb_lengths(model, profile, betas).detach().cpu().numpy()
    if loss_value is None or not np.all(np.isfinite(fitted_values)):
        raise FloatingPointError("shape optimization did not produce a finite result")
    residuals = fitted_values.astype(np.float64) - target_values.astype(np.float64)
    fitted = {
        limb.name: float(value)
        for limb, value in zip(profile.shape_limbs, fitted_values, strict=True)
    }
    metrics = {
        "loss": float(loss_value),
        "mean_abs_limb_error": float(np.mean(np.abs(residuals))),
        "max_abs_limb_error": float(np.max(np.abs(residuals))),
        "beta_l2": float(np.mean(betas.detach().cpu().numpy() ** 2)),
        "shape_method": "asf_lengths",
        "profile": profile.name,
    }
    for limb, residual in zip(profile.shape_limbs, residuals, strict=True):
        metrics[f"residual_{limb.name}"] = float(residual)
    observations = LimbLengthSummary(
        count=1,
        median=observed,
        mean=observed.copy(),
        mad={name: 0.0 for name in observed},
        frame_ids=(),
        selection_mode="asf_lengths",
    )
    return ShapeFitResult(
        betas=betas.detach().cpu().numpy()[0].astype(np.float64),
        gender=str(gender).lower(),
        source_sequences=(skeleton.source_path.stem,),
        limb_length_observations=observations,
        fitted_limb_lengths=fitted,
        fit_metrics=metrics,
    )


def _smpl_limb_lengths(model, profile: CMUProfile, betas):
    import torch

    # Limb lengths are evaluated in the neutral rest pose so motion cannot leak
    # into the subject-shape estimate.
    zeros3 = torch.zeros((betas.shape[0], 3), dtype=betas.dtype, device=betas.device)
    zeros69 = torch.zeros((betas.shape[0], 69), dtype=betas.dtype, device=betas.device)
    output = model(betas=betas, body_pose=zeros69, global_orient=zeros3, transl=zeros3)
    lengths = []
    for limb in profile.shape_limbs:
        start = output.joints[:, SMPL_JOINT_INDEX[limb.smpl_start]]
        end = output.joints[:, SMPL_JOINT_INDEX[limb.smpl_end]]
        lengths.append(torch.linalg.norm(end - start, dim=-1))
    return torch.stack(lengths, dim=-1)[0]


def refine_shape_from_c3d(
    skeleton: ASFSkeleton,
    motion: AMCMotion,
    profile: CMUProfile,
    trajectories: C3DTrajectories,
    initial: ShapeFitResult,
    *,
    model_root: str | Path = "models/smpl_models",
    device: str = "cpu",
    progress: ProgressCallback | None = None,
) -> ShapeFitResult:
    """Refine ASF-initialized betas against synchronized surface markers.

    AMC rotations remain authoritative. The marker stage adjusts only the
    subject betas plus small per-frame translation nuisance terms; it does not
    re-estimate pose or perform tracker-oriented pose analysis.
    """

    import torch

    settings = profile.marker_shape_refinement
    if not settings.enabled:
        return initial
    try:
        layout, layout_source = resolve_marker_vertices(settings)
    except MarkerLayoutUnavailable as exc:
        if settings.missing_layout == "error":
            raise
        metrics = dict(initial.fit_metrics)
        metrics.update(
            {
                "marker_refinement_status": "skipped_missing_layout",
                "marker_refinement_reason": str(exc),
            }
        )
        if progress is not None:
            progress("marker shape refinement", 1, 1, "skipped: layout unavailable")
        return _replace_shape_metrics(initial, metrics)

    name_to_point = {name: index for index, name in enumerate(trajectories.marker_names)}
    common_names = sorted(set(name_to_point) & set(layout))
    if len(common_names) < settings.min_markers:
        message = (
            f"C3D/layout overlap has {len(common_names)} markers; profile requires "
            f"{settings.min_markers}"
        )
        if settings.missing_layout == "error":
            raise ValueError(message)
        metrics = dict(initial.fit_metrics)
        metrics.update(
            {
                "marker_refinement_status": "skipped_insufficient_markers",
                "marker_refinement_reason": message,
                "marker_refinement_markers": float(len(common_names)),
            }
        )
        if progress is not None:
            progress("marker shape refinement", 1, 1, "skipped: insufficient markers")
        return _replace_shape_metrics(initial, metrics)

    point_indices = np.asarray([name_to_point[name] for name in common_names], dtype=np.int64)
    vertex_indices = np.asarray([layout[name] for name in common_names], dtype=np.int64)
    marker_valid = trajectories.valid[:, point_indices]
    usable_frames = np.flatnonzero(np.sum(marker_valid, axis=1) >= settings.min_markers)
    if len(usable_frames) == 0:
        raise ValueError("C3D has no frame with the required valid surface markers")
    selected_positions = np.linspace(
        0,
        len(usable_frames) - 1,
        min(settings.max_frames, len(usable_frames)),
        dtype=np.int64,
    )
    frame_indices = usable_frames[selected_positions]
    observed = trajectories.points[frame_indices][:, point_indices]
    observed = np.einsum(
        "ij,tmj->tmi",
        settings.source_to_smpl,
        observed,
    )
    valid = marker_valid[frame_indices] & np.all(np.isfinite(observed), axis=2)

    initial_retarget = retarget_to_smpl(
        skeleton,
        motion,
        profile,
        betas=initial.betas,
        gender=initial.gender,
        model_root=model_root,
        device=device,
    )
    model = load_smpl_model(
        model_root,
        gender=initial.gender,
        batch_size=len(frame_indices),
        num_betas=len(initial.betas),
        device=device,
    )
    vertex_count = int(model.v_template.shape[0])
    if np.any(vertex_indices >= vertex_count):
        invalid = {
            name: int(index)
            for name, index in zip(common_names, vertex_indices, strict=True)
            if index >= vertex_count
        }
        raise ValueError(
            f"marker layout {layout_source} has vertices outside base SMPL's "
            f"0..{vertex_count - 1}: {invalid}"
        )

    initial_values = np.asarray(initial.betas, dtype=np.float32)
    initial_tensor = torch.as_tensor(
        initial_values, dtype=torch.float32, device=device
    ).view(1, -1).clone()
    # Keep the anchor in distinct storage. ``torch.as_tensor`` may otherwise
    # alias the NumPy buffer and move the supposed anchor with the parameter.
    betas = torch.nn.Parameter(initial_tensor.clone())
    frame_offsets = torch.nn.Parameter(
        torch.zeros((len(frame_indices), 3), dtype=torch.float32, device=device)
    )
    poses = torch.as_tensor(
        initial_retarget.poses[frame_indices], dtype=torch.float32, device=device
    )
    root_positions = torch.as_tensor(
        _root_positions(skeleton, motion, profile.source_to_smpl)[frame_indices],
        dtype=torch.float32,
        device=device,
    )
    observed_tensor = torch.as_tensor(observed, dtype=torch.float32, device=device)
    valid_tensor = torch.as_tensor(valid, dtype=torch.bool, device=device)
    vertex_tensor = torch.as_tensor(vertex_indices, dtype=torch.long, device=device)
    asf_target = torch.as_tensor(
        [initial.limb_length_observations.median[limb.name] for limb in profile.shape_limbs],
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.Adam([betas, frame_offsets], lr=0.02)
    zeros3 = torch.zeros((len(frame_indices), 3), dtype=torch.float32, device=device)
    zeros69 = torch.zeros((len(frame_indices), 69), dtype=torch.float32, device=device)
    progress_label = "marker shape refinement"
    if progress is not None:
        progress(progress_label, 0, settings.iterations, None)

    initial_rmse = None
    final_rmse = None
    final_loss = None
    best_betas = betas.detach().clone()
    best_offsets = frame_offsets.detach().clone()
    for iteration in range(1, settings.iterations + 1):
        optimizer.zero_grad()
        beta_batch = betas.expand(len(frame_indices), -1)
        rest = model(
            betas=beta_batch,
            body_pose=zeros69,
            global_orient=zeros3,
            transl=zeros3,
        )
        translation = root_positions - rest.joints[:, 0] + frame_offsets
        output = model(
            betas=beta_batch,
            global_orient=poses[:, :3],
            body_pose=poses[:, 3:],
            transl=translation,
        )
        predicted = output.vertices.index_select(1, vertex_tensor)
        residual = predicted[valid_tensor] - observed_tensor[valid_tensor]
        marker_loss = torch.nn.functional.huber_loss(
            residual,
            torch.zeros_like(residual),
            delta=0.03,
            reduction="mean",
        )
        rest_joints = rest.joints[0]
        predicted_limbs = torch.stack(
            [
                torch.linalg.norm(
                    rest_joints[SMPL_JOINT_INDEX[limb.smpl_end]]
                    - rest_joints[SMPL_JOINT_INDEX[limb.smpl_start]]
                )
                for limb in profile.shape_limbs
            ]
        )
        asf_loss = torch.nn.functional.huber_loss(
            predicted_limbs,
            asf_target,
            delta=0.03,
            reduction="mean",
        )
        anchor_loss = torch.mean((betas - initial_tensor).square())
        translation_loss = torch.mean(frame_offsets.square())
        loss = settings.marker_weight * marker_loss
        loss = loss + settings.asf_weight * asf_loss
        loss = loss + settings.beta_anchor_weight * anchor_loss
        loss = loss + settings.translation_l2 * translation_loss
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("C3D marker shape refinement produced non-finite loss")
        rmse = torch.sqrt(torch.mean(residual.square()))
        if initial_rmse is None:
            initial_rmse = float(rmse.detach().cpu())
        current_loss = float(loss.detach().cpu())
        if final_loss is None or current_loss < final_loss:
            final_loss = current_loss
            final_rmse = float(rmse.detach().cpu())
            best_betas = betas.detach().clone()
            best_offsets = frame_offsets.detach().clone()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            betas.clamp_(-4.0, 4.0)
            frame_offsets.clamp_(-0.1, 0.1)
        if progress is not None:
            progress(
                progress_label,
                iteration,
                settings.iterations,
                f"rmse={float(rmse.detach().cpu()):.4f}m",
            )

    with torch.no_grad():
        betas.copy_(best_betas)
        frame_offsets.copy_(best_offsets)
    beta_values = betas.detach().cpu().numpy()[0].astype(np.float64)
    with torch.no_grad():
        fitted_values = _smpl_limb_lengths(model, profile, betas).detach().cpu().numpy()
    fitted = {
        limb.name: float(value)
        for limb, value in zip(profile.shape_limbs, fitted_values, strict=True)
    }
    residuals = fitted_values.astype(np.float64) - asf_target.detach().cpu().numpy().astype(np.float64)
    metrics = dict(initial.fit_metrics)
    metrics.update(
        {
            "loss": float(final_loss),
            "shape_method": "asf_lengths+c3d_surface_markers",
            "marker_refinement_status": "applied",
            "marker_refinement_layout": layout_source,
            "marker_refinement_markers": float(len(common_names)),
            "marker_refinement_frames": float(len(frame_indices)),
            "marker_initial_rmse_metres": float(initial_rmse),
            "marker_final_rmse_metres": float(final_rmse),
            "marker_translation_correction_rms_metres": float(
                np.sqrt(np.mean(frame_offsets.detach().cpu().numpy() ** 2))
            ),
            "mean_abs_limb_error": float(np.mean(np.abs(residuals))),
            "max_abs_limb_error": float(np.max(np.abs(residuals))),
            "beta_l2": float(np.mean(beta_values**2)),
        }
    )
    for limb, residual in zip(profile.shape_limbs, residuals, strict=True):
        metrics[f"residual_{limb.name}"] = float(residual)
    return ShapeFitResult(
        betas=beta_values,
        gender=initial.gender,
        source_sequences=tuple(dict.fromkeys((*initial.source_sequences, trajectories.metadata.source_path.stem))),
        limb_length_observations=initial.limb_length_observations,
        fitted_limb_lengths=fitted,
        fit_metrics=metrics,
    )


def _replace_shape_metrics(
    result: ShapeFitResult,
    metrics: dict[str, float],
) -> ShapeFitResult:
    return ShapeFitResult(
        betas=result.betas.copy(),
        gender=result.gender,
        source_sequences=result.source_sequences,
        limb_length_observations=result.limb_length_observations,
        fitted_limb_lengths=result.fitted_limb_lengths.copy(),
        fit_metrics=metrics,
    )
