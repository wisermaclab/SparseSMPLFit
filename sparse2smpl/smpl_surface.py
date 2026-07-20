# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Shared batched base-SMPL surface generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .geometry import ensure_outward_face_winding
from .models import load_smpl_model


@dataclass(frozen=True)
class SurfaceFrames:
    """Selected SMPL surface frames, body joints, topology, and source indices."""

    vertices: NDArray[np.float32]
    joints: NDArray[np.float32]
    faces: NDArray[np.int64]
    frame_indices: NDArray[np.int64]


def generate_smpl_surface(
    poses: NDArray[np.float64],
    trans: NDArray[np.float64],
    betas: NDArray[np.float64],
    gender: str,
    frame_indices: NDArray[np.int64],
    *,
    model_root: str | Path = "models/smpl_models",
    batch_size: int = 64,
    device: str = "cpu",
) -> SurfaceFrames:
    """Run base SMPL in batches and return selected surface/body frames."""
    import torch

    pose_values = np.asarray(poses, dtype=np.float64)
    translations = np.asarray(trans, dtype=np.float64)
    beta_values = np.asarray(betas, dtype=np.float64).reshape(-1)
    if pose_values.ndim != 2 or pose_values.shape[1] != 72:
        raise ValueError("base-SMPL poses must have shape (T, 72)")
    if translations.shape != (pose_values.shape[0], 3):
        raise ValueError("base-SMPL trans must have shape (T, 3)")
    if beta_values.shape != (10,):
        raise ValueError("base-SMPL surface rendering requires ten betas")
    # Selection happens before tensor conversion so only requested frames consume
    # accelerator memory.
    indices = np.asarray(frame_indices, dtype=np.int64).reshape(-1)
    if len(indices) == 0 or np.any(indices < 0) or np.any(indices >= pose_values.shape[0]):
        raise ValueError("frame_indices contains no frames or an out-of-range index")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model = load_smpl_model(
        model_root,
        gender=gender,
        batch_size=min(batch_size, len(indices)),
        num_betas=len(beta_values),
        device=device,
    )
    vertex_chunks: list[NDArray[np.float32]] = []
    joint_chunks: list[NDArray[np.float32]] = []
    # Rendering is inference-only; disabling autograd substantially reduces the
    # memory footprint for long sequences.
    with torch.no_grad():
        for offset in range(0, len(indices), batch_size):
            chunk_indices = indices[offset : offset + batch_size]
            chunk_poses = torch.as_tensor(pose_values[chunk_indices], dtype=torch.float32, device=device)
            chunk_trans = torch.as_tensor(translations[chunk_indices], dtype=torch.float32, device=device)
            chunk_betas = torch.as_tensor(beta_values, dtype=torch.float32, device=device).view(1, -1)
            # Shape is subject-level but SMPL expects one beta row per pose.
            chunk_betas = chunk_betas.repeat(len(chunk_indices), 1)
            output = model(
                betas=chunk_betas,
                global_orient=chunk_poses[:, :3],
                body_pose=chunk_poses[:, 3:],
                transl=chunk_trans,
            )
            vertex_chunks.append(output.vertices.detach().cpu().numpy().astype(np.float32))
            joint_chunks.append(output.joints[:, :24].detach().cpu().numpy().astype(np.float32))
    vertices = np.concatenate(vertex_chunks, axis=0)
    joints = np.concatenate(joint_chunks, axis=0)
    # Topology is constant across frames, so the first surface is sufficient for
    # checking and, if necessary, correcting triangle winding.
    faces = ensure_outward_face_winding(vertices[0], np.asarray(model.faces, dtype=np.uint32))
    return SurfaceFrames(
        vertices=vertices,
        joints=joints,
        faces=faces.astype(np.int64, copy=False),
        frame_indices=indices.copy(),
    )
