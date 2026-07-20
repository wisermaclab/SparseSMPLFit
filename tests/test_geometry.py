# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

import numpy as np
import pytest

from sparse2smpl.geometry import (
    ensure_outward_face_winding,
    face_winding_signed_volume,
    facing_from_landmarks,
    root_frame_from_landmarks,
    yaw_from_facing,
)


def _cube_mesh():
    vertices = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 3, 2],
            [0, 2, 1],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    return vertices, faces


def test_ensure_outward_face_winding_flips_inward_closed_mesh():
    vertices, outward = _cube_mesh()
    inward = outward[:, [0, 2, 1]]

    assert face_winding_signed_volume(vertices, outward) > 0.0
    assert face_winding_signed_volume(vertices, inward) < 0.0
    np.testing.assert_array_equal(ensure_outward_face_winding(vertices, outward), outward)
    np.testing.assert_array_equal(ensure_outward_face_winding(vertices, inward), outward)


def test_facing_convention_returns_positive_z_for_canonical_body():
    facing = facing_from_landmarks(
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        (
            ([-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]),
            ([-0.3, 1.0, 0.0], [0.3, 1.0, 0.0]),
        ),
    )

    np.testing.assert_allclose(facing, [0.0, 0.0, 1.0], atol=1e-8)
    assert yaw_from_facing(facing) == pytest.approx(0.0)


def test_root_frame_columns_follow_smpl_axes_for_canonical_body():
    frame = root_frame_from_landmarks(
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        (
            ([-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]),
            ([-0.3, 1.0, 0.0], [0.3, 1.0, 0.0]),
        ),
    )

    np.testing.assert_allclose(frame, np.eye(3), atol=1e-8)


def test_root_frame_orthogonalizes_up_against_facing():
    frame = root_frame_from_landmarks(
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.1],
        (
            ([-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]),
            ([-0.3, 1.0, 0.1], [0.3, 1.0, 0.1]),
        ),
    )

    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(np.cross(frame[:, 0], frame[:, 1]), frame[:, 2], atol=1e-8)
