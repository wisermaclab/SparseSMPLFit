# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Dataset-agnostic surface visualizer for AMASS-like SMPL sequences."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .runtime import discover_device
from .smpl_surface import SurfaceFrames, generate_smpl_surface


@dataclass(frozen=True)
class AMASSSequence:
    """Base-SMPL view of an AMASS-like motion archive."""

    poses: NDArray[np.float64]
    trans: NDArray[np.float64]
    betas: NDArray[np.float64]
    gender: str
    mocap_framerate: float
    times: NDArray[np.float64]
    frame_ids: NDArray
    source_pose_dimension: int
    world_up_axis: str = "z"
    world_forward_axis: str = "-y"

    def __post_init__(self) -> None:
        convention = _world_coordinate_convention(
            self.world_up_axis,
            self.world_forward_axis,
        )
        object.__setattr__(self, "world_up_axis", convention.world_up_axis)
        object.__setattr__(self, "world_forward_axis", convention.world_forward_axis)

    @property
    def frame_count(self) -> int:
        return int(self.poses.shape[0])


@dataclass(frozen=True)
class RenderResult:
    output_path: Path
    output_kind: str
    rendered_frames: int
    source_frames: int
    first_frame_index: int
    last_frame_index: int
    playback_fps: float | None


@dataclass(frozen=True)
class _WorldCoordinateConvention:
    world_up_axis: str
    world_forward_axis: str
    up_index: int
    plot_axes: tuple[int, int, int]
    plot_signs: tuple[int, int, int]
    plot_axis_labels: tuple[str, str, str]


_WORLD_COORDINATE_CONVENTIONS = {
    ("y", "z"): _WorldCoordinateConvention(
        world_up_axis="y",
        world_forward_axis="z",
        up_index=1,
        plot_axes=(0, 2, 1),
        plot_signs=(1, 1, 1),
        plot_axis_labels=("x left", "z forward", "y up"),
    ),
    ("z", "-y"): _WorldCoordinateConvention(
        world_up_axis="z",
        world_forward_axis="-y",
        up_index=2,
        plot_axes=(0, 1, 2),
        plot_signs=(1, -1, 1),
        plot_axis_labels=("x left", "-y forward", "z up"),
    ),
}


def load_amass_sequence(
    path: str | Path,
    *,
    allow_time_offset: bool = False,
) -> AMASSSequence:
    """Load base SMPL or common AMASS SMPL-H/SMPL-X pose layouts.

    Base-SMPL ``(T, 72)`` poses are used as-is. Common AMASS layouts with 66
    body values (root plus 21 body joints), optionally followed by hand/face
    values, are adapted to base SMPL by appending identity rotations for the two
    base-SMPL hand joints. Extra shape coefficients are ignored after beta 10.
    ``allow_time_offset`` is an explicit visualization-only compatibility mode:
    a uniformly sampled nonzero ``times`` array is shifted to start at zero for
    playback. The default preserves the strict zero-based clip contract.
    """
    source_path = Path(path)
    with np.load(source_path, allow_pickle=False) as data:
        required = [name for name in ("poses", "trans", "betas", "gender") if name not in data]
        if required:
            raise ValueError(f"AMASS-like archive is missing fields: {required}")
        source_poses = np.asarray(data["poses"], dtype=np.float64)
        if source_poses.ndim != 2:
            raise ValueError("AMASS-like poses must be a two-dimensional array")
        if source_poses.shape[0] == 0:
            raise ValueError("AMASS-like sequence contains no frames")
        poses = _base_smpl_poses(source_poses)
        trans = np.asarray(data["trans"], dtype=np.float64)
        if trans.shape != (poses.shape[0], 3):
            raise ValueError("AMASS-like trans must have shape (T, 3)")
        source_betas = np.asarray(data["betas"], dtype=np.float64).reshape(-1)
        if len(source_betas) < 10:
            raise ValueError("AMASS-like betas must contain at least ten coefficients")
        betas = source_betas[:10].copy()
        gender = _decode_scalar_string(data["gender"]).lower()
        if gender not in {"neutral", "male", "female"}:
            raise ValueError("AMASS-like gender must be neutral, male, or female")
        framerate_key = (
            "mocap_framerate"
            if "mocap_framerate" in data
            else "mocap_frame_rate"
            if "mocap_frame_rate" in data
            else None
        )
        if framerate_key is None:
            raise ValueError("AMASS-like archive is missing mocap_framerate")
        mocap_framerate = float(np.asarray(data[framerate_key]).item())
        if not np.isfinite(mocap_framerate) or mocap_framerate <= 0.0:
            raise ValueError("mocap_framerate must be positive")
        _validate_mocap_time_length(
            data,
            frame_count=poses.shape[0],
            mocap_framerate=mocap_framerate,
        )
        if "times" in data:
            times = np.asarray(data["times"], dtype=np.float64)
            if times.shape != (poses.shape[0],) or not np.all(np.isfinite(times)):
                raise ValueError("AMASS-like times must be a finite array shaped (T,)")
            if not np.isclose(times[0], 0.0, atol=1e-9):
                if not allow_time_offset:
                    raise ValueError("AMASS-like times must start at zero")
                times = times - times[0]
                times[0] = 0.0
            if len(times) > 1:
                deltas = np.diff(times)
                if np.any(deltas <= 0.0):
                    raise ValueError("AMASS-like times must be strictly increasing")
                if not np.allclose(deltas, 1.0 / mocap_framerate, rtol=1e-6, atol=1e-9):
                    raise ValueError("AMASS-like times are inconsistent with mocap_framerate")
        else:
            # Standard AMASS archives commonly carry only a frame rate.  Keep
            # them compatible while exposing explicit elapsed seconds to all
            # downstream visualization code.
            times = np.arange(poses.shape[0], dtype=np.float64) / mocap_framerate
        if (
            "source_frame_ids" in data
            and len(data["source_frame_ids"]) == poses.shape[0]
            and np.any(np.asarray(data["source_frame_ids"]).astype(str) != "")
        ):
            frame_ids = np.asarray(data["source_frame_ids"]).copy()
        elif "frame_ids" in data and len(data["frame_ids"]) == poses.shape[0]:
            frame_ids = np.asarray(data["frame_ids"]).copy()
        else:
            frame_ids = np.arange(poses.shape[0], dtype=np.int64)
        convention = _archive_world_coordinate_convention(data)
    if not np.all(np.isfinite(poses)) or not np.all(np.isfinite(trans)):
        raise ValueError("AMASS-like poses/trans contain non-finite values")
    if not np.all(np.isfinite(betas)):
        raise ValueError("AMASS-like betas contain non-finite values")
    return AMASSSequence(
        poses=poses,
        trans=trans,
        betas=betas,
        gender=gender,
        mocap_framerate=mocap_framerate,
        times=times,
        frame_ids=frame_ids,
        source_pose_dimension=int(source_poses.shape[1]),
        world_up_axis=convention.world_up_axis,
        world_forward_axis=convention.world_forward_axis,
    )


def select_frame_indices(
    frame_count: int,
    *,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    max_frames: int | None = None,
) -> NDArray[np.int64]:
    """Resolve an explicit half-open frame range for rendering."""
    if frame_count <= 0:
        raise ValueError("sequence contains no frames")
    if start < 0 or start >= frame_count:
        raise ValueError(f"start must be in [0, {frame_count - 1}]")
    resolved_stop = frame_count if stop is None else int(stop)
    if resolved_stop <= start or resolved_stop > frame_count:
        raise ValueError(f"stop must be in [{start + 1}, {frame_count}]")
    if stride <= 0:
        raise ValueError("stride must be positive")
    indices = np.arange(start, resolved_stop, stride, dtype=np.int64)
    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        indices = indices[:max_frames]
    if len(indices) == 0:
        raise ValueError("frame selection is empty")
    return indices


def generate_surface_frames(
    sequence: AMASSSequence,
    frame_indices: NDArray[np.int64],
    *,
    model_root: str | Path = "models/smpl_models",
    batch_size: int = 64,
    device: str = "cpu",
) -> SurfaceFrames:
    """Run base SMPL in batches and return surface vertices and body joints."""
    return generate_smpl_surface(
        sequence.poses,
        sequence.trans,
        sequence.betas,
        sequence.gender,
        frame_indices,
        model_root=model_root,
        batch_size=batch_size,
        device=device,
    )


def render_smpl_surface(
    sequence: AMASSSequence,
    frame_indices: NDArray[np.int64],
    output_path: str | Path,
    *,
    model_root: str | Path = "models/smpl_models",
    batch_size: int = 64,
    device: str = "cpu",
    camera_mode: str = "follow",
    playback_fps: float | None = None,
    elev: float = 12.0,
    azim: float = -72.0,
    show_joints: bool = False,
    dpi: int = 120,
) -> RenderResult:
    """Render an AMASS-like sequence to PNG, GIF, MP4, or a PNG directory."""
    import matplotlib

    matplotlib.use("Agg")
    output = Path(output_path)
    suffix = output.suffix.lower()
    if suffix not in {"", ".png", ".gif", ".mp4"}:
        raise ValueError("output must be a .png preview, .gif/.mp4 animation, or a directory")
    indices = np.asarray(frame_indices, dtype=np.int64).reshape(-1)
    if suffix == ".png" and len(indices) > 6:
        positions = np.linspace(0, len(indices) - 1, 6, dtype=np.int64)
        indices = indices[positions]
    frames = generate_surface_frames(
        sequence,
        indices,
        model_root=model_root,
        batch_size=batch_size,
        device=device,
    )
    convention = _world_coordinate_convention(
        sequence.world_up_axis,
        sequence.world_forward_axis,
    )
    vertices, joints = _camera_space(
        frames.vertices,
        frames.joints,
        camera_mode=camera_mode,
        convention=convention,
    )
    plot_vertices = _plot_coordinates(vertices, convention)
    plot_joints = _plot_coordinates(joints, convention)
    if suffix == ".png":
        output.parent.mkdir(parents=True, exist_ok=True)
        _render_contact_sheet(
            sequence,
            frames,
            plot_vertices,
            plot_joints,
            output,
            elev,
            azim,
            show_joints,
            dpi,
            convention,
        )
        output_kind = "preview"
        fps = None
    elif suffix in {".gif", ".mp4"}:
        output.parent.mkdir(parents=True, exist_ok=True)
        fps = _resolved_playback_fps(sequence.mocap_framerate, frames.frame_indices, playback_fps)
        _render_animation(
            sequence,
            frames,
            plot_vertices,
            plot_joints,
            output,
            fps,
            elev,
            azim,
            show_joints,
            dpi,
            convention,
        )
        output_kind = "animation"
    else:
        output.mkdir(parents=True, exist_ok=True)
        _render_frame_directory(
            sequence,
            frames,
            plot_vertices,
            plot_joints,
            output,
            elev,
            azim,
            show_joints,
            dpi,
            convention,
        )
        output_kind = "frames"
        fps = None
    return RenderResult(
        output_path=output,
        output_kind=output_kind,
        rendered_frames=len(frames.frame_indices),
        source_frames=sequence.frame_count,
        first_frame_index=int(frames.frame_indices[0]),
        last_frame_index=int(frames.frame_indices[-1]),
        playback_fps=fps,
    )


def _base_smpl_poses(source_poses: NDArray[np.float64]) -> NDArray[np.float64]:
    dimension = source_poses.shape[1]
    if dimension == 72:
        return source_poses.copy()
    if dimension == 66 or dimension >= 156:
        padding = np.zeros((source_poses.shape[0], 6), dtype=np.float64)
        return np.concatenate([source_poses[:, :66], padding], axis=1)
    raise ValueError(
        f"unsupported pose dimension {dimension}; expected base-SMPL 72, "
        "SMPL-H body 66, or a common AMASS layout with at least 156 values"
    )


def _decode_scalar_string(value) -> str:
    scalar = np.asarray(value).item()
    return scalar.decode("utf-8") if isinstance(scalar, bytes) else str(scalar)


def _world_coordinate_convention(
    world_up_axis: str,
    world_forward_axis: str,
) -> _WorldCoordinateConvention:
    up_axis = str(world_up_axis).strip().lower()
    if up_axis.startswith("+"):
        up_axis = up_axis[1:]
    forward_axis = str(world_forward_axis).strip().lower()
    if forward_axis.startswith("+"):
        forward_axis = forward_axis[1:]
    key = (up_axis, forward_axis)
    if key not in _WORLD_COORDINATE_CONVENTIONS:
        raise ValueError(
            "world_up_axis/world_forward_axis must use a supported right-handed "
            "x-left convention: y/z (+z forward) or z/-y"
        )
    return _WORLD_COORDINATE_CONVENTIONS[key]


def _archive_world_coordinate_convention(
    data,
) -> _WorldCoordinateConvention:
    has_up_axis = "world_up_axis" in data
    has_forward_axis = "world_forward_axis" in data
    if has_up_axis != has_forward_axis:
        raise ValueError(
            "world_up_axis and world_forward_axis must be provided together"
        )
    if has_up_axis:
        up_axis = _scalar_string_metadata(data["world_up_axis"], "world_up_axis")
        forward_axis = _scalar_string_metadata(
            data["world_forward_axis"],
            "world_forward_axis",
        )
    else:
        # Standard AMASS files commonly omit explicit axis metadata. Their
        # world convention is Z-up/-Y-forward regardless of SMPL pose layout.
        up_axis, forward_axis = "z", "-y"
    return _world_coordinate_convention(up_axis, forward_axis)


def _scalar_string_metadata(value, field_name: str) -> str:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in {"S", "U"}:
        raise ValueError(f"{field_name} must be a scalar string")
    return _decode_scalar_string(array)


def _validate_mocap_time_length(
    data,
    *,
    frame_count: int,
    mocap_framerate: float,
) -> None:
    if "mocap_time_length" not in data:
        return
    stored = np.asarray(data["mocap_time_length"])
    if stored.shape != () or stored.dtype.kind not in {"i", "u", "f"}:
        raise ValueError("mocap_time_length must be a finite numeric scalar")
    stored_seconds = float(stored.item())
    if not np.isfinite(stored_seconds):
        raise ValueError("mocap_time_length must be a finite numeric scalar")
    expected_seconds = frame_count / mocap_framerate
    if not np.isclose(stored_seconds, expected_seconds, rtol=1e-6, atol=1e-9):
        raise ValueError(
            "mocap_time_length must equal frame_count / mocap_framerate"
        )


def _camera_space(
    vertices,
    joints,
    *,
    camera_mode: str,
    convention: _WorldCoordinateConvention,
):
    if camera_mode not in {"follow", "world"}:
        raise ValueError("camera_mode must be follow or world")
    transformed_vertices = vertices.copy()
    transformed_joints = joints.copy()
    if camera_mode == "follow":
        horizontal_root = joints[:, 0].copy()
        horizontal_root[:, convention.up_index] = 0.0
        transformed_vertices -= horizontal_root[:, None]
        transformed_joints -= horizontal_root[:, None]
    return transformed_vertices, transformed_joints


def _plot_coordinates(values, convention: _WorldCoordinateConvention):
    coordinates = np.asarray(values, dtype=np.float64)
    if coordinates.ndim == 0 or coordinates.shape[-1] != 3:
        raise ValueError("world coordinates must end with an xyz dimension")
    return coordinates[..., list(convention.plot_axes)] * np.asarray(
        convention.plot_signs,
        dtype=coordinates.dtype,
    )


def _render_contact_sheet(
    sequence,
    frames,
    vertices,
    joints,
    output,
    elev,
    azim,
    show_joints,
    dpi,
    convention,
):
    import matplotlib.pyplot as plt

    columns = min(3, len(frames.frame_indices))
    rows = int(np.ceil(len(frames.frame_indices) / columns))
    fig = plt.figure(figsize=(4.6 * columns, 4.8 * rows))
    bounds = _fixed_bounds(vertices)
    for position, frame_index in enumerate(frames.frame_indices):
        ax = fig.add_subplot(rows, columns, position + 1, projection="3d")
        _draw_surface(ax, vertices[position], frames.faces, joints[position], show_joints)
        _style_axis(ax, bounds, elev, azim, convention)
        ax.set_title(_frame_title(sequence, int(frame_index)), fontsize=9)
    fig.tight_layout(pad=1.2)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def _render_animation(
    sequence,
    frames,
    vertices,
    joints,
    output,
    fps,
    elev,
    azim,
    show_joints,
    dpi,
    convention,
):
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6.4, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    bounds = _fixed_bounds(vertices)
    _style_axis(ax, bounds, elev, azim, convention)
    surface = _draw_surface(ax, vertices[0], frames.faces, joints[0], False)
    scatter = None
    if show_joints:
        scatter = ax.scatter(
            joints[0, :, 0], joints[0, :, 1], joints[0, :, 2], s=8, color="#264653", depthshade=False
        )
    title = ax.set_title(_frame_title(sequence, int(frames.frame_indices[0])), fontsize=10)

    def update(position):
        surface.set_verts(vertices[position][frames.faces])
        if scatter is not None:
            scatter._offsets3d = (
                joints[position, :, 0],
                joints[position, :, 1],
                joints[position, :, 2],
            )
        title.set_text(_frame_title(sequence, int(frames.frame_indices[position])))
        return tuple(item for item in (surface, scatter, title) if item is not None)

    movie = animation.FuncAnimation(
        fig,
        update,
        frames=len(frames.frame_indices),
        interval=1000.0 / fps,
        blit=False,
    )
    if output.suffix.lower() == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        if not animation.writers.is_available("ffmpeg"):
            plt.close(fig)
            raise RuntimeError("MP4 rendering requires ffmpeg; use a .gif or .png output instead")
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    movie.save(output, writer=writer, dpi=dpi)
    plt.close(fig)


def _render_frame_directory(
    sequence,
    frames,
    vertices,
    joints,
    output,
    elev,
    azim,
    show_joints,
    dpi,
    convention,
):
    import matplotlib.pyplot as plt

    bounds = _fixed_bounds(vertices)
    for position, frame_index in enumerate(frames.frame_indices):
        fig = plt.figure(figsize=(6.4, 6.4))
        ax = fig.add_subplot(111, projection="3d")
        _draw_surface(ax, vertices[position], frames.faces, joints[position], show_joints)
        _style_axis(ax, bounds, elev, azim, convention)
        ax.set_title(_frame_title(sequence, int(frame_index)), fontsize=10)
        fig.tight_layout(pad=1.0)
        fig.savefig(output / f"frame_{int(frame_index):06d}.png", dpi=dpi, facecolor="white")
        plt.close(fig)


def _draw_surface(ax, vertices, faces, joints, show_joints):
    surface = ax.plot_trisurf(
        vertices[:, 0],
        vertices[:, 1],
        vertices[:, 2],
        triangles=faces,
        color="#d6a27b",
        linewidth=0.0,
        antialiased=True,
        shade=True,
    )
    if show_joints:
        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], s=8, color="#264653", depthshade=False)
    return surface


def _fixed_bounds(vertices):
    plotting = np.asarray(vertices).reshape(-1, 3)
    minimum = np.min(plotting, axis=0)
    maximum = np.max(plotting, axis=0)
    center = (minimum + maximum) / 2.0
    radius = max(float(np.max(maximum - minimum)) * 0.56, 0.25)
    return center, radius


def _style_axis(ax, bounds, elev, azim, convention):
    center, radius = bounds
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.set_xlabel(convention.plot_axis_labels[0], fontsize=8)
    ax.set_ylabel(convention.plot_axis_labels[1], fontsize=8)
    ax.set_zlabel(convention.plot_axis_labels[2], fontsize=8)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=elev, azim=azim)


def _frame_title(sequence: AMASSSequence, frame_index: int) -> str:
    frame_id = sequence.frame_ids[frame_index]
    seconds = float(sequence.times[frame_index])
    return f"frame {frame_id} · {seconds:.2f} s"


def _resolved_playback_fps(source_fps, frame_indices, requested_fps):
    if requested_fps is not None:
        fps = float(requested_fps)
    elif len(frame_indices) > 1:
        median_step = float(np.median(np.diff(frame_indices)))
        fps = float(source_fps) / median_step
    else:
        fps = min(float(source_fps), 30.0)
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("playback_fps must be positive")
    return min(fps, 120.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visualize-smpl",
        description="Render a dataset-agnostic AMASS-like SMPL surface sequence.",
    )
    parser.add_argument("motion_npz", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=".png contact sheet, .gif/.mp4 animation, or suffix-free PNG directory",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("models/smpl_models"),
    )
    parser.add_argument("--start", type=int, default=0, help="first zero-based frame index")
    parser.add_argument("--stop", type=int, help="exclusive zero-based stop index")
    parser.add_argument("--stride", type=int, default=1, help="render every Nth source frame")
    parser.add_argument("--max-frames", type=int, help="limit frames after applying range/stride")
    parser.add_argument("--fps", type=float, help="override animation playback FPS")
    parser.add_argument("--camera", choices=("follow", "world"), default="follow")
    parser.add_argument("--show-joints", action="store_true")
    parser.add_argument("--elev", type=float, default=12.0)
    parser.add_argument("--azim", type=float, default=-72.0)
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sequence = load_amass_sequence(args.motion_npz)
    frame_indices = select_frame_indices(
        sequence.frame_count,
        start=args.start,
        stop=args.stop,
        stride=args.stride,
        max_frames=args.max_frames,
    )
    result = render_smpl_surface(
        sequence,
        frame_indices,
        args.output,
        model_root=args.model_root,
        batch_size=args.batch_size,
        device=discover_device(),
        camera_mode=args.camera,
        playback_fps=args.fps,
        elev=args.elev,
        azim=args.azim,
        show_joints=args.show_joints,
        dpi=args.dpi,
    )
    payload = {
        "motion_npz": str(args.motion_npz),
        "output_path": str(result.output_path),
        "output_kind": result.output_kind,
        "rendered_frames": result.rendered_frames,
        "source_frames": result.source_frames,
        "frame_range": [result.first_frame_index, result.last_frame_index],
        "playback_fps": result.playback_fps,
        "camera": args.camera,
        "source_pose_dimension": sequence.source_pose_dimension,
        "base_smpl_pose_dimension": int(sequence.poses.shape[1]),
        "world_up_axis": sequence.world_up_axis,
        "world_forward_axis": sequence.world_forward_axis,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
