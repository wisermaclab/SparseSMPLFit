# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Diagnostic plot generation for pose fitting outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .pose_fit import PoseFitResult
from .profiles import SkeletonProfile


def write_pose_diagnostics(
    result: PoseFitResult,
    output_dir: str | Path,
    *,
    model_root: str | Path | None = None,
    profile: SkeletonProfile | None = None,
) -> list[Path]:
    """Write profile-driven pose diagnostic plots."""
    import matplotlib

    # Use a non-interactive backend so diagnostics work in CI, containers, and
    # remote release jobs without a display server.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Scalar diagnostics require no proprietary body model and are always
    # emitted; skeleton/mesh overlays depend on optional context supplied by the
    # caller.
    paths = [
        _plot_root_facing(result, out_dir / "root_facing_dot.png", plt),
        _plot_vposer_prior(result, out_dir / "vposer_prior.png", plt),
        _plot_profile_keypoint_errors(result, out_dir / "per_keypoint_error.png", plt),
    ]
    if profile is not None:
        paths.insert(0, _plot_profile_skeleton_overlay(result, profile, out_dir / "skeleton_overlay.png", plt))
        if model_root is not None:
            paths.insert(
                1,
                _plot_profile_mesh_overlay(
                    result,
                    profile,
                    Path(model_root),
                    out_dir / "mesh_skeleton_overlay.png",
                    plt,
                ),
            )
    return paths


def _plot_profile_skeleton_overlay(result: PoseFitResult, profile: SkeletonProfile, path: Path, plt) -> Path:
    frame_indices = _profile_diagnostic_frame_indices(result)
    edges = _profile_target_edges(profile)
    fig = plt.figure(figsize=(5 * len(frame_indices), 5))
    for plot_idx, frame_idx in enumerate(frame_indices, start=1):
        ax = fig.add_subplot(1, len(frame_indices), plot_idx, projection="3d")
        _draw_profile_skeleton(ax, result.target_joints[frame_idx], profile.target_names, edges, "tab:blue", "source")
        _draw_profile_skeleton(ax, result.fitted_joints[frame_idx], profile.target_names, edges, "tab:orange", "SMPL fit")
        ax.set_title(_profile_frame_title(result, frame_idx), fontsize=9, pad=10)
        ax.set_xlabel("x left")
        ax.set_ylabel("z forward")
        ax.set_zlabel("y up")
        _set_equal_axes(ax, result.target_joints[frame_idx], result.fitted_joints[frame_idx])
        if plot_idx == 1:
            ax.legend(loc="upper left")
    fig.tight_layout(pad=2.0)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_profile_keypoint_errors(result: PoseFitResult, path: Path, plt) -> Path:
    names = _result_target_names(result)
    fig, ax = plt.subplots(figsize=(max(10, 0.36 * len(names)), 4.8))
    cmap = plt.get_cmap("tab20")
    for idx, name in enumerate(names):
        ax.plot(
            result.per_joint_errors[:, idx],
            color=cmap(idx % 20),
            linewidth=1.0,
            marker=_keypoint_marker(name),
            markersize=3,
            label=name,
        )
    ax.set_xlabel("frame")
    ax.set_ylabel("error")
    ax.set_title("Per-Target Error")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=4 if len(names) > 15 else 3, fontsize=6.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_profile_mesh_overlay(
    result: PoseFitResult,
    profile: SkeletonProfile,
    model_root: Path,
    path: Path,
    plt,
) -> Path:
    frame_indices = _profile_diagnostic_frame_indices(result)
    # Generate surfaces only for representative frames to keep plotting time and
    # memory bounded on long sequences.
    vertices, faces, smpl_joints = _smpl_vertices(result, model_root, frame_indices)
    edges = _profile_target_edges(profile)
    fig = plt.figure(figsize=(5.5 * len(frame_indices), 5.5))

    for plot_idx, frame_idx in enumerate(frame_indices, start=1):
        ax = fig.add_subplot(1, len(frame_indices), plot_idx, projection="3d")
        verts = vertices[plot_idx - 1]
        body_joints = smpl_joints[plot_idx - 1]
        ax.plot_trisurf(
            verts[:, 0],
            verts[:, 2],
            verts[:, 1],
            triangles=faces,
            color="#b9bec7",
            alpha=0.28,
            linewidth=0.02,
            edgecolor="#8e949d",
            shade=True,
        )
        _draw_smpl_body_skeleton(ax, body_joints, "#2ca25f", "SMPL body")
        _draw_profile_skeleton(ax, result.target_joints[frame_idx], profile.target_names, edges, "tab:blue", "source")
        _draw_profile_skeleton(
            ax,
            result.fitted_joints[frame_idx],
            profile.target_names,
            edges,
            "tab:orange",
            "SMPL fit",
        )
        ax.set_title(_profile_frame_title(result, frame_idx), fontsize=9, pad=10)
        ax.set_xlabel("x left")
        ax.set_ylabel("z forward")
        ax.set_zlabel("y up")
        _set_equal_axes(ax, verts, body_joints, result.target_joints[frame_idx], result.fitted_joints[frame_idx])
        ax.view_init(elev=14, azim=-72)
        if plot_idx == 1:
            ax.legend(loc="upper left")

    fig.tight_layout(pad=2.0)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_root_facing(result: PoseFitResult, path: Path, plt) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(result.root_facing_dot, color="tab:green", marker="o", markersize=4)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("frame")
    ax.set_ylabel("dot")
    ax.set_title("Root Facing Dot")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_vposer_prior(result: PoseFitResult, path: Path, plt) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(len(result.vposer_prior_logprob))
    ax.plot(
        x,
        result.vposer_prior_logprob,
        color="tab:purple",
        marker="o",
        markersize=4,
        label="log p(z)",
    )
    ax.set_xlabel("frame")
    ax.set_ylabel("log probability")
    ax.set_title("VPoser Prior Log Probability")
    ax.grid(True, alpha=0.25)

    ax_energy = ax.twinx()
    ax_energy.plot(
        x,
        result.vposer_prior_energy,
        color="tab:red",
        alpha=0.45,
        linewidth=1.2,
        label="energy",
    )
    ax_energy.set_ylabel("energy")

    handles, labels = ax.get_legend_handles_labels()
    energy_handles, energy_labels = ax_energy.get_legend_handles_labels()
    ax.legend(handles + energy_handles, labels + energy_labels, loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _keypoint_marker(name: str) -> str:
    lower = name.lower()
    if name.startswith("Left_") or lower.startswith("left_"):
        return "^"
    if name.startswith("Right_") or lower.startswith("right_"):
        return "s"
    return "o"


def _draw_profile_skeleton(
    ax,
    joints: np.ndarray,
    joint_names: tuple[str, ...],
    edges: list[tuple[int, int]],
    color: str,
    label: str,
) -> None:
    # Marker shapes encode laterality independently of color, improving printed
    # and color-vision-deficient readability.
    midline = [idx for idx, name in enumerate(joint_names) if not _is_left(name) and not _is_right(name)]
    left = [idx for idx, name in enumerate(joint_names) if _is_left(name)]
    right = [idx for idx, name in enumerate(joint_names) if _is_right(name)]
    if midline:
        _scatter_points(ax, joints[midline], color=color, marker="o", size=28, label=label)
    if left:
        _scatter_points(ax, joints[left], color=color, marker="^", size=38, label=None if midline else label)
    if right:
        _scatter_points(
            ax,
            joints[right],
            color=color,
            marker="s",
            size=34,
            label=None if midline or left else label,
        )
    for start, end in edges:
        ax.plot(
            [joints[start, 0], joints[end, 0]],
            [joints[start, 2], joints[end, 2]],
            [joints[start, 1], joints[end, 1]],
            color=color,
            alpha=0.85,
            linewidth=1.8,
        )


def _is_left(name: str) -> bool:
    return name.startswith("Left_") or name.startswith("left_")


def _is_right(name: str) -> bool:
    return name.startswith("Right_") or name.startswith("right_")


def _draw_smpl_body_skeleton(ax, joints: np.ndarray, color: str, label: str) -> None:
    # Explicit base-SMPL indices avoid coupling diagnostics to a profile's sparse
    # target set or source-skeleton topology.
    edges = (
        (0, 1),
        (1, 4),
        (4, 7),
        (7, 10),
        (0, 2),
        (2, 5),
        (5, 8),
        (8, 11),
        (0, 3),
        (3, 6),
        (6, 9),
        (9, 12),
        (12, 15),
        (9, 13),
        (13, 16),
        (16, 18),
        (18, 20),
        (9, 14),
        (14, 17),
        (17, 19),
        (19, 21),
    )
    midline = [0, 3, 6, 9, 12, 15]
    left = [1, 4, 7, 10, 13, 16, 18, 20]
    right = [2, 5, 8, 11, 14, 17, 19, 21]
    _scatter_points(ax, joints[midline], color=color, marker="o", size=24, label=label)
    _scatter_points(ax, joints[left], color=color, marker="^", size=36)
    _scatter_points(ax, joints[right], color=color, marker="s", size=32)
    for start, end in edges:
        ax.plot(
            [joints[start, 0], joints[end, 0]],
            [joints[start, 2], joints[end, 2]],
            [joints[start, 1], joints[end, 1]],
            color=color,
            alpha=0.75,
            linewidth=1.1,
        )


def _scatter_points(
    ax,
    points: np.ndarray,
    *,
    color: str,
    marker: str,
    size: int,
    label: str | None = None,
) -> None:
    ax.scatter(
        points[:, 0],
        points[:, 2],
        points[:, 1],
        color=color,
        marker=marker,
        s=size,
        edgecolor="white",
        linewidth=0.6,
        depthshade=False,
        zorder=12,
        label=label,
    )


def _set_equal_axes(ax, *point_sets: np.ndarray) -> None:
    # Matplotlib's default independent axis scaling distorts body proportions;
    # use one radius for x, z, and y while retaining the package's display order.
    pts = np.concatenate(point_sets, axis=0)
    x = pts[:, 0]
    y = pts[:, 2]
    z = pts[:, 1]
    center = np.asarray([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, (z.min() + z.max()) / 2])
    radius = max(float(np.ptp(x)), float(np.ptp(y)), float(np.ptp(z)), 1e-3) / 2
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def _profile_diagnostic_frame_indices(result: PoseFitResult) -> list[int]:
    num_frames = len(result.frame_ids)
    if num_frames == 0:
        return []
    # Include temporal coverage plus the worst keypoint and prior frames. A set
    # naturally deduplicates cases where those criteria choose the same frame.
    frame_indices = set(np.linspace(0, num_frames - 1, num=min(3, num_frames), dtype=int))
    if result.per_joint_errors.size:
        worst_flat = int(np.argmax(result.per_joint_errors))
        worst_frame, _ = np.unravel_index(worst_flat, result.per_joint_errors.shape)
        frame_indices.add(worst_frame)
    if np.any(np.isfinite(result.vposer_prior_energy)):
        finite_energy = np.where(np.isfinite(result.vposer_prior_energy), result.vposer_prior_energy, -np.inf)
        frame_indices.add(int(np.argmax(finite_energy)))
    return sorted(int(idx) for idx in frame_indices)


def _profile_frame_title(result: PoseFitResult, frame_idx: int) -> str:
    max_error = float(np.max(result.per_joint_errors[frame_idx]))
    return f"{result.frame_ids[frame_idx]}\nmax err {max_error:.3f}"


def _profile_target_edges(profile: SkeletonProfile) -> list[tuple[int, int]]:
    target_index = profile.target_index
    edges = []
    # Source edges may reference raw joints that are not fitted targets; draw
    # only edges whose endpoints exist in the result arrays.
    for _, start_name, end_name in profile.source_edges:
        if start_name in target_index and end_name in target_index:
            edges.append((target_index[start_name], target_index[end_name]))
    return edges


def _result_target_names(result: PoseFitResult) -> list[str]:
    if result.target_joint_names is not None:
        return [str(name) for name in result.target_joint_names]
    return [f"target_{idx:02d}" for idx in range(result.per_joint_errors.shape[1])]


def _smpl_vertices(result: PoseFitResult, model_root: Path, frame_indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from .smpl_surface import generate_smpl_surface

    surface = generate_smpl_surface(
        result.poses,
        result.trans,
        result.betas,
        result.gender,
        np.asarray(frame_indices, dtype=np.int64),
        model_root=model_root,
        batch_size=max(1, len(frame_indices)),
    )
    return surface.vertices, surface.faces, surface.joints
