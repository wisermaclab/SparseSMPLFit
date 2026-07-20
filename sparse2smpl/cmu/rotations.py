# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Small NumPy rotation helpers used by the direct CMU retargeter."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def axis_rotation(axis: str, angle: float) -> NDArray[np.float64]:
    """Return an active right-handed column-vector rotation."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    if axis.lower() == "x":
        return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis.lower() == "y":
        return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    if axis.lower() == "z":
        return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    raise ValueError(f"unsupported rotation axis {axis!r}")


def compose_euler(angles: ArrayLike, order: str | tuple[str, ...]) -> NDArray[np.float64]:
    """Compose ASF's fixed-reference Euler rotations for active column vectors.

    ASF evaluates ``XYZ`` left to right about fixed axes.  In the active,
    column-vector convention used here that produces ``Rz @ Ry @ Rx``.  After
    transposing Acclaim's row-vector notation, the local motion is composed as
    ``C @ M @ C.T``.
    """
    axes = tuple(str(token).lower().removeprefix("r") for token in order)
    values = np.asarray(angles, dtype=np.float64).reshape(-1)
    if len(axes) != len(values):
        raise ValueError(f"rotation order has {len(axes)} axes but {len(values)} values")
    # Pre-multiplication implements fixed-reference rotations for active column
    # vectors; changing this order would produce intrinsic Euler rotations.
    result = np.eye(3, dtype=np.float64)
    for axis, angle in zip(axes, values, strict=True):
        result = axis_rotation(axis, float(angle)) @ result
    return result


def axis_angle_to_matrix(rotvec: ArrayLike) -> NDArray[np.float64]:
    """Convert one or more axis-angle vectors to proper rotation matrices."""
    vectors = np.asarray(rotvec, dtype=np.float64)
    original_shape = vectors.shape
    if original_shape[-1:] != (3,):
        raise ValueError("axis-angle input must end in dimension 3")
    flat = vectors.reshape(-1, 3)
    output = np.empty((len(flat), 3, 3), dtype=np.float64)
    for index, vector in enumerate(flat):
        theta = float(np.linalg.norm(vector))
        if theta < 1e-12:
            # The second-order Rodrigues expansion avoids division by a tiny
            # angle while remaining accurate near the identity.
            skew = _skew(vector)
            output[index] = np.eye(3) + skew + 0.5 * (skew @ skew)
            continue
        axis = vector / theta
        skew = _skew(axis)
        output[index] = np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)
    return output.reshape(original_shape[:-1] + (3, 3))


def matrix_to_axis_angle(matrices: ArrayLike) -> NDArray[np.float64]:
    """Convert proper rotation matrices to stable principal axis-angle vectors."""
    rotations = np.asarray(matrices, dtype=np.float64)
    if rotations.shape[-2:] != (3, 3):
        raise ValueError("rotation matrix input must end in shape (3, 3)")
    flat = rotations.reshape(-1, 3, 3)
    output = np.empty((len(flat), 3), dtype=np.float64)
    for index, matrix in enumerate(flat):
        # Quaternion conversion is numerically stable near pi, where recovering
        # the axis directly from the matrix skew terms is ill-conditioned.
        quaternion = _matrix_to_quaternion(matrix)
        if quaternion[0] < 0.0:
            quaternion = -quaternion
        sin_half = float(np.linalg.norm(quaternion[1:]))
        if sin_half < 1e-12:
            output[index] = 2.0 * quaternion[1:]
        else:
            angle = 2.0 * np.arctan2(sin_half, float(quaternion[0]))
            output[index] = quaternion[1:] * (angle / sin_half)
    return output.reshape(rotations.shape[:-2] + (3,))


def unwrap_axis_angle_sequence(rotvecs: ArrayLike) -> NDArray[np.float64]:
    """Choose equivalent 2-pi branches that stay close to the prior frame.

    The represented matrices are unchanged. This only prevents artificial
    jumps when a smooth motion crosses the principal axis-angle branch at pi.
    Input may be ``(T, 3)`` or ``(T, J, 3)``.
    """
    values = np.asarray(rotvecs, dtype=np.float64)
    if values.ndim not in {2, 3} or values.shape[-1] != 3:
        raise ValueError("axis-angle sequence must have shape (T, 3) or (T, J, 3)")
    tracks = values[:, None, :] if values.ndim == 2 else values
    output = tracks.copy()
    for joint in range(tracks.shape[1]):
        for frame in range(1, tracks.shape[0]):
            vector = tracks[frame, joint]
            angle = float(np.linalg.norm(vector))
            if angle < 1e-10:
                continue
            axis = vector / angle
            previous = output[frame - 1, joint]
            # Search the nearest equivalent 2π branch around the analytical
            # projection rather than assuming only principal values.
            center = int(np.rint(np.dot(previous - vector, axis) / (2.0 * np.pi)))
            candidates = [vector + (2.0 * np.pi * offset) * axis for offset in range(center - 1, center + 2)]
            output[frame, joint] = min(candidates, key=lambda candidate: np.linalg.norm(candidate - previous))
    return output[:, 0] if values.ndim == 2 else output


def validate_rotation_matrices(matrices: ArrayLike, *, atol: float = 1e-6) -> None:
    """Validate finiteness, orthogonality, and determinant +1 for rotations.

    Args:
        matrices: Array ending in shape ``(3, 3)``.
        atol: Absolute tolerance used for orthogonality and determinant checks.

    Raises:
        ValueError: If any input is non-finite or is not a proper rotation.
    """

    rotations = np.asarray(matrices, dtype=np.float64)
    if rotations.shape[-2:] != (3, 3):
        raise ValueError("rotation matrices must end in shape (3, 3)")
    if not np.all(np.isfinite(rotations)):
        raise ValueError("rotation matrices contain non-finite values")
    identity = np.eye(3, dtype=np.float64)
    if not np.allclose(np.swapaxes(rotations, -1, -2) @ rotations, identity, atol=atol):
        raise ValueError("rotation matrices are not orthogonal")
    determinants = np.linalg.det(rotations)
    if not np.allclose(determinants, 1.0, atol=atol):
        raise ValueError("rotation matrices must have determinant +1")


def _skew(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    x, y, z = vector
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def _matrix_to_quaternion(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    trace = float(np.trace(matrix))
    # Choose the branch with the largest stable denominator to limit precision
    # loss for rotations whose trace is close to -1.
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quaternion = np.asarray(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        diagonal = np.diag(matrix)
        axis = int(np.argmax(diagonal))
        if axis == 0:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]))
            quaternion = np.asarray(
                [(matrix[2, 1] - matrix[1, 2]) / scale, 0.25 * scale,
                 (matrix[0, 1] + matrix[1, 0]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale]
            )
        elif axis == 1:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]))
            quaternion = np.asarray(
                [(matrix[0, 2] - matrix[2, 0]) / scale,
                 (matrix[0, 1] + matrix[1, 0]) / scale, 0.25 * scale,
                 (matrix[1, 2] + matrix[2, 1]) / scale]
            )
        else:
            scale = 2.0 * np.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]))
            quaternion = np.asarray(
                [(matrix[1, 0] - matrix[0, 1]) / scale,
                 (matrix[0, 2] + matrix[2, 0]) / scale,
                 (matrix[1, 2] + matrix[2, 1]) / scale, 0.25 * scale]
            )
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError("could not convert degenerate matrix to quaternion")
    return quaternion / norm
