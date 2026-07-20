# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Coordinate transforms and orientation initialization utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def normalize(vector: ArrayLike, eps: float = 1e-8) -> NDArray[np.float64]:
    """Return a unit vector, raising on near-zero length."""
    vec = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    if np.any(norm < eps):
        raise ValueError("cannot normalize a near-zero vector")
    return vec / norm


def facing_from_landmarks(
    up_start: ArrayLike,
    up_end: ArrayLike,
    left_pairs: tuple[tuple[ArrayLike, ArrayLike], ...],
) -> NDArray[np.float64]:
    """Estimate subject-facing direction from generic torso landmarks.

    Each left pair is ordered as ``(right_landmark, left_landmark)``. The
    returned direction follows the profile convention ``facing = -cross(up,
    left_dir)`` in SMPL model coordinates.
    """
    up = normalize(np.asarray(up_end, dtype=np.float64) - np.asarray(up_start, dtype=np.float64))
    # Averaging multiple bilateral pairs makes facing less sensitive to a noisy
    # shoulder or hip landmark.
    left_terms = [
        np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
        for right, left in left_pairs
    ]
    left_dir = normalize(np.sum(left_terms, axis=0))
    return normalize(-np.cross(up, left_dir))


def root_frame_from_landmarks(
    up_start: ArrayLike,
    up_end: ArrayLike,
    left_pairs: tuple[tuple[ArrayLike, ArrayLike], ...],
) -> NDArray[np.float64]:
    """Build a right-handed SMPL root frame from generic torso landmarks.

    Columns are local SMPL axes expressed in world/model coordinates:
    x=subject-left, y=up, z=facing.
    """
    up_hint = normalize(np.asarray(up_end, dtype=np.float64) - np.asarray(up_start, dtype=np.float64))
    facing = facing_from_landmarks(up_start, up_end, left_pairs)
    # Gram-Schmidt removes any facing component from the measured up vector
    # before constructing the final orthonormal frame.
    up = up_hint - np.sum(up_hint * facing) * facing
    up = normalize(up)
    left = normalize(np.cross(up, facing))
    return np.stack([left, up, facing], axis=1)


def yaw_from_facing(facing: ArrayLike) -> float:
    """Return SMPL-space yaw in radians for root +z to align with facing."""
    face = normalize(facing)
    return float(np.arctan2(face[0], face[2]))


def yaw_matrix(yaw: float) -> NDArray[np.float64]:
    """Return a y-axis yaw rotation matrix in SMPL coordinates."""
    sin_yaw = float(np.sin(yaw))
    cos_yaw = float(np.cos(yaw))
    return np.asarray(
        [
            [cos_yaw, 0.0, sin_yaw],
            [0.0, 1.0, 0.0],
            [-sin_yaw, 0.0, cos_yaw],
        ],
        dtype=np.float64,
    )


def unwrap_and_smooth(values: ArrayLike, window: int = 5) -> NDArray[np.float64]:
    """Unwrap angular values and apply a centered moving average."""
    arr = np.unwrap(np.asarray(values, dtype=np.float64))
    if window <= 1 or arr.size < 3:
        return arr
    window = min(int(window), arr.size)
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return arr
    pad = window // 2
    # Edge padding preserves the frame count and avoids artificial wraparound
    # between the start and end of a sequence.
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def smooth_points(points: ArrayLike, window: int = 5) -> NDArray[np.float64]:
    """Apply a centered moving average to an NxD array."""
    pts = np.asarray(points, dtype=np.float64)
    if window <= 1 or pts.shape[0] < 3:
        return pts.copy()
    window = min(int(window), pts.shape[0])
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return pts.copy()
    pad = window // 2
    padded = np.pad(pts, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    out = np.empty_like(pts, dtype=np.float64)
    for dim in range(pts.shape[1]):
        out[:, dim] = np.convolve(padded[:, dim], kernel, mode="valid")
    return out


def face_winding_signed_volume(vertices: ArrayLike, faces: ArrayLike) -> float:
    """Return the signed volume implied by a closed triangular mesh winding."""
    verts = np.asarray(vertices, dtype=np.float64)
    tri_faces = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("vertices must have shape [V, 3]")
    if tri_faces.ndim != 2 or tri_faces.shape[1] != 3:
        raise ValueError("faces must have shape [F, 3]")
    if tri_faces.size == 0:
        return 0.0
    tri = verts[tri_faces]
    # Translating near the vertex centroid improves numerical stability without
    # changing the volume implied by a closed surface.
    origin = np.mean(verts, axis=0)
    shifted = tri - origin[None, None, :]
    return float(
        np.sum(
            np.einsum(
                "ij,ij->i",
                shifted[:, 0],
                np.cross(shifted[:, 1], shifted[:, 2]),
            )
        )
        / 6.0
    )


def ensure_outward_face_winding(
    vertices: ArrayLike,
    faces: ArrayLike,
    *,
    volume_epsilon: float = 1e-12,
) -> NDArray[np.uint32]:
    """Return faces wound so normals point outward for a closed mesh.

    Degenerate or open meshes with near-zero signed volume are left unchanged.
    """
    verts = np.asarray(vertices)
    if verts.ndim == 3:
        if verts.shape[0] == 0:
            raise ValueError("vertices sequence must contain at least one frame")
        verts = verts[0]
    tri_faces = np.asarray(faces, dtype=np.uint32)
    signed_volume = face_winding_signed_volume(verts, tri_faces)
    # Negative signed volume indicates inward winding under the right-hand rule.
    if signed_volume < -float(volume_epsilon):
        return tri_faces[:, [0, 2, 1]].copy()
    return tri_faces.copy()
