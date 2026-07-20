# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Timestamp-aligned SMPL/AVI comparison helpers for the Jupyter notebook.

The code is intentionally dataset-agnostic.  AVI discovery uses provenance in
an AMASS-like NPZ when present, but only searches within the caller-provided
data directory.  Camera parameters are explicit inputs and never modify the
motion's pose or translation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import warnings

import numpy as np
from numpy.typing import NDArray

from .visualize import AMASSSequence


SMPL_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def last_timestamp(self) -> float:
        return (self.frame_count - 1) / self.fps


@dataclass(frozen=True)
class SyncedFrames:
    motion_indices: NDArray[np.int64]
    video_indices: NDArray[np.int64] | None
    timestamps: NDArray[np.float64]
    playback_fps: float
    maximum_sync_error: float


@dataclass(frozen=True)
class InteractiveComparison:
    """Separate comparison and mesh/skeleton canvases with independent controls.

    Some notebook frontends do not initialize an ipympl canvas reliably when
    it is nested inside another widget.  Each canvas is therefore exposed as a
    top-level display object.  ``comparison_canvas`` is absent when no AVI is
    available; ``skeleton_canvas`` is always present.
    """

    comparison_canvas: object | None
    skeleton_canvas: object
    comparison_figure: object | None
    skeleton_figure: object
    comparison_controls: object | None
    skeleton_controls: object
    comparison_play: object | None
    comparison_frame_slider: object | None
    comparison_update_frame: object | None
    comparison_play_link: object | None
    skeleton_play: object
    skeleton_frame_slider: object
    skeleton_update_frame: object
    skeleton_play_link: object

    @property
    def controls(self):
        """Backward-compatible alias for the mesh/skeleton controls."""
        return self.skeleton_controls

    @property
    def play(self):
        """Backward-compatible alias for the mesh/skeleton play widget."""
        return self.skeleton_play

    @property
    def frame_slider(self):
        """Backward-compatible alias for the mesh/skeleton frame slider."""
        return self.skeleton_frame_slider

    @property
    def update_frame(self):
        """Backward-compatible alias for the mesh/skeleton update callback."""
        return self.skeleton_update_frame

    @property
    def play_link(self):
        """Backward-compatible alias for the mesh/skeleton widget link."""
        return self.skeleton_play_link

    @property
    def canvas(self):
        """Backward-compatible alias for the primary mesh/skeleton canvas."""
        return self.skeleton_canvas

    @property
    def figure(self):
        """Backward-compatible alias for the primary mesh/skeleton figure."""
        return self.skeleton_figure


@dataclass(frozen=True)
class PerspectiveCamera:
    """Fixed pinhole camera in SMPL world coordinates.

    Coordinates follow the repository convention: x is subject-left, y is up,
    and z is forward.  Intrinsics are specified at ``reference_size`` and are
    scaled when rendering to another image size.  This is an explicit display
    camera; the comparison helpers do not estimate or imply source-camera
    calibration.
    """

    position: NDArray[np.float64]
    target: NDArray[np.float64]
    world_up: NDArray[np.float64]
    focal_px: float
    principal_px: tuple[float, float] | None = None
    reference_size: tuple[int, int] = (320, 240)
    near_clip: float = 1.0e-3

    def __post_init__(self) -> None:
        position = _vector3(self.position, "camera position")
        target = _vector3(self.target, "camera target")
        world_up = _vector3(self.world_up, "camera world_up")
        if np.linalg.norm(target - position) < 1.0e-9:
            raise ValueError("camera position and target must differ")
        if np.linalg.norm(world_up) < 1.0e-9:
            raise ValueError("camera world_up must be nonzero")
        if not np.isfinite(self.focal_px) or self.focal_px <= 0.0:
            raise ValueError("camera focal_px must be positive")
        width, height = self.reference_size
        if width <= 0 or height <= 0:
            raise ValueError("camera reference_size must be positive")
        if not np.isfinite(self.near_clip) or self.near_clip <= 0.0:
            raise ValueError("camera near_clip must be positive")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "world_up", world_up)

    def project(
        self,
        vertices: NDArray[np.floating],
        width: int,
        height: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Project world vertices to pixel coordinates and return camera depth."""
        points = np.asarray(vertices, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("vertices must have shape (V, 3)")
        if width <= 0 or height <= 0:
            raise ValueError("render dimensions must be positive")
        forward = _normalize(self.target - self.position, "camera forward")
        right = _normalize(np.cross(forward, self.world_up), "camera right")
        up = _normalize(np.cross(right, forward), "camera up")
        relative = points - self.position
        depth = relative @ forward
        reference_width, reference_height = self.reference_size
        scale_x = width / reference_width
        scale_y = height / reference_height
        if self.principal_px is None:
            principal_x = (width - 1) / 2.0
            principal_y = (height - 1) / 2.0
        else:
            principal_x = float(self.principal_px[0]) * scale_x
            principal_y = float(self.principal_px[1]) * scale_y
        safe_depth = np.where(np.abs(depth) < self.near_clip, self.near_clip, depth)
        horizontal = principal_x + self.focal_px * scale_x * (relative @ right) / safe_depth
        vertical = principal_y - self.focal_px * scale_y * (relative @ up) / safe_depth
        return np.column_stack((horizontal, vertical)), depth


def discover_source_avi(
    motion_npz: str | Path,
    data_root: str | Path,
    *,
    explicit_path: str | Path | None = None,
) -> Path | None:
    """Find a source AVI, with automatic discovery confined to ``data_root``."""
    motion_path = Path(motion_npz).expanduser().resolve()
    root = Path(data_root).expanduser().resolve()
    if explicit_path is not None:
        explicit = Path(explicit_path).expanduser()
        if not explicit.is_absolute():
            explicit = (root.parent / explicit).resolve()
        else:
            explicit = explicit.resolve()
        return explicit if explicit.is_file() else None
    if not root.is_dir() or not motion_path.is_file():
        return None

    metadata = _npz_string_metadata(motion_path)
    candidates: list[Path] = []
    source_avi = metadata.get("source_avi")
    if source_avi:
        candidates.append(_resolve_metadata_path(source_avi, root.parent))
    # New archives use format-neutral provenance; source_amc remains readable
    # for sequences produced before the profile-driven source CLI.
    source_motion = metadata.get("source_motion") or metadata.get("source_amc")
    if source_motion:
        motion_source_path = _resolve_metadata_path(source_motion, root.parent)
        name = motion_source_path.name
        if name.lower().endswith(".amc.txt"):
            candidates.append(motion_source_path.with_name(name[:-8] + ".avi"))
        else:
            candidates.append(motion_source_path.with_suffix(".avi"))

    sequence_names = [
        value
        for value in (
            metadata.get("source_sequence"),
            metadata.get("source_sequence_id"),
            motion_path.stem,
        )
        if value
    ]
    avi_files = sorted(
        path.resolve()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".avi"
    )
    lowered_names = {str(name).lower() for name in sequence_names}
    candidates.extend(path for path in avi_files if path.stem.lower() in lowered_names)

    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if _is_within(resolved, root) and resolved.is_file():
            return resolved
    return None


def discover_profile_reference_camera(
    motion_npz: str | Path,
    *,
    explicit_profile: str | Path | None = None,
) -> tuple[PerspectiveCamera | None, Path | None]:
    """Load an optional uncalibrated display camera from a motion's profile.

    An explicit custom path or built-in profile name takes precedence. Without
    one, the archive's ``profile`` or ``retarget_profile`` scalar is matched to
    the name declared by a bundled profile. The returned path identifies the
    profile even when it contains no visualization camera.
    """

    from .profiles import parse_visualization_reference_camera
    from .resources import (
        BUILTIN_PROFILE_NAMES,
        builtin_profile_path,
        resolve_profile_path,
    )

    import yaml

    motion_path = Path(motion_npz).expanduser().resolve()
    profile_path: Path | None = None
    if explicit_profile is not None:
        profile_path = resolve_profile_path(explicit_profile).expanduser().resolve()
        if not profile_path.is_file():
            raise FileNotFoundError(f"visualization profile not found: {profile_path}")
    elif motion_path.is_file():
        metadata = _npz_string_metadata(motion_path)
        identities = {
            value.casefold()
            for value in (
                metadata.get("profile"),
                metadata.get("retarget_profile"),
            )
            if value
        }
        for name in BUILTIN_PROFILE_NAMES:
            candidate = builtin_profile_path(name)
            payload = yaml.safe_load(candidate.read_text())
            if not isinstance(payload, dict):
                continue
            declared_name = str(payload.get("name", name)).strip().casefold()
            if name.casefold() in identities or declared_name in identities:
                profile_path = candidate.resolve()
                break

    if profile_path is None:
        return None, None
    payload = yaml.safe_load(profile_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"profile {profile_path} must contain a YAML mapping")
    settings = parse_visualization_reference_camera(payload, profile_path)
    if settings is None:
        return None, profile_path
    camera = PerspectiveCamera(
        position=np.asarray(settings.position, dtype=np.float64),
        target=np.asarray(settings.target, dtype=np.float64),
        world_up=np.asarray(settings.up, dtype=np.float64),
        focal_px=settings.focal_px,
        principal_px=settings.principal_px,
        reference_size=settings.reference_size,
        near_clip=settings.near_clip,
    )
    return camera, profile_path


def probe_avi(path: str | Path) -> VideoInfo:
    """Read AVI timing and dimensions with OpenCV."""
    cv2 = _import_cv2()
    video_path = Path(path).expanduser().resolve()
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"could not open AVI: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        capture.release()
    if not np.isfinite(fps) or fps <= 0.0:
        raise RuntimeError(f"AVI reports an invalid frame rate: {video_path}")
    if frame_count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"AVI reports invalid dimensions/frame count: {video_path}")
    return VideoInfo(video_path, fps, frame_count, width, height)


def optional_video_info(path: str | Path | None) -> VideoInfo | None:
    """Probe an optional AVI, warning and returning None when it is unusable."""
    if path is None:
        return None
    try:
        return probe_avi(path)
    except (ImportError, RuntimeError) as error:
        warnings.warn(f"AVI panel disabled: {error}", stacklevel=2)
        return None


def synchronize_frames(
    sequence: AMASSSequence,
    *,
    target_fps: float | None = None,
    video_info: VideoInfo | None = None,
    video_time_offset_seconds: float = 0.0,
    start_seconds: float = 0.0,
    stop_seconds: float | None = None,
    max_frames: int | None = None,
) -> SyncedFrames:
    """Select nearest motion/video samples on one real-time output clock.

    A ``None`` target uses the slowest available native source rate. Explicit
    rates remain useful for downsampling, but upsampling is rejected because
    this visualizer selects observed samples rather than interpolating motion.
    ``video_time_offset_seconds`` aligns a zero-based motion segment with its
    original position in a longer source video.
    """
    native_limit = sequence.mocap_framerate
    if video_info is not None:
        native_limit = min(native_limit, video_info.fps)
    resolved_target_fps = native_limit if target_fps is None else float(target_fps)
    if not np.isfinite(resolved_target_fps) or resolved_target_fps <= 0.0:
        raise ValueError("target_fps must be positive")
    if resolved_target_fps > native_limit + 1.0e-9:
        raise ValueError(f"target_fps cannot exceed the slowest source rate ({native_limit:g} Hz)")
    video_offset = float(video_time_offset_seconds)
    if not np.isfinite(video_offset) or video_offset < 0.0:
        raise ValueError("video_time_offset_seconds must be finite and nonnegative")
    if video_info is None and video_offset != 0.0:
        raise ValueError("video_time_offset_seconds requires video_info")
    if video_info is not None and video_offset > video_info.last_timestamp + 1.0e-12:
        raise ValueError("video_time_offset_seconds lies after the source video")
    if start_seconds < 0.0 or not np.isfinite(start_seconds):
        raise ValueError("start_seconds must be finite and nonnegative")
    if stop_seconds is not None and (
        not np.isfinite(stop_seconds) or stop_seconds <= start_seconds
    ):
        raise ValueError("stop_seconds must be finite and greater than start_seconds")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")

    motion_times = _motion_timestamps(sequence)
    common_end = float(motion_times[-1])
    if video_info is not None:
        common_end = min(common_end, video_info.last_timestamp - video_offset)
    if stop_seconds is not None:
        common_end = min(common_end, float(stop_seconds))
    if start_seconds > common_end + 1.0e-12:
        raise ValueError("start_seconds lies after the available common duration")

    count = int(np.floor((common_end - start_seconds) * resolved_target_fps + 1.0e-9)) + 1
    timestamps = start_seconds + np.arange(count, dtype=np.float64) / resolved_target_fps
    timestamps = timestamps[timestamps <= common_end + 1.0e-9]
    if max_frames is not None:
        timestamps = timestamps[:max_frames]
    if len(timestamps) == 0:
        raise ValueError("time selection contains no frames")
    motion_indices = _nearest_indices(motion_times, timestamps)
    motion_error = np.abs(motion_times[motion_indices] - timestamps)

    video_indices = None
    video_error = np.zeros_like(motion_error)
    if video_info is not None:
        video_timestamps = timestamps + video_offset
        video_indices = np.rint(video_timestamps * video_info.fps).astype(np.int64)
        video_indices = np.clip(video_indices, 0, video_info.frame_count - 1)
        video_error = np.abs(video_indices / video_info.fps - video_timestamps)
    maximum_error = float(max(np.max(motion_error), np.max(video_error)))
    return SyncedFrames(
        motion_indices=motion_indices,
        video_indices=video_indices,
        timestamps=timestamps,
        playback_fps=float(resolved_target_fps),
        maximum_sync_error=maximum_error,
    )


def decode_avi_frames(
    video_info: VideoInfo,
    frame_indices: NDArray[np.integer],
) -> NDArray[np.uint8]:
    """Decode requested AVI frames in one sequential pass and return RGB."""
    cv2 = _import_cv2()
    requested = np.asarray(frame_indices, dtype=np.int64).reshape(-1)
    if len(requested) == 0:
        raise ValueError("AVI frame selection is empty")
    if np.any(requested < 0) or np.any(requested >= video_info.frame_count):
        raise ValueError("AVI frame selection is out of range")
    unique = np.unique(requested)
    wanted = {int(index) for index in unique}
    decoded: dict[int, NDArray[np.uint8]] = {}
    capture = cv2.VideoCapture(str(video_info.path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"could not open AVI: {video_info.path}")
        last_needed = int(unique[-1])
        for index in range(last_needed + 1):
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError(f"AVI decoding stopped at frame {index}: {video_info.path}")
            if index in wanted:
                decoded[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    missing = [int(index) for index in unique if int(index) not in decoded]
    if missing:
        raise RuntimeError(f"AVI frames were not decoded: {missing[:5]}")
    return np.stack([decoded[int(index)] for index in requested], axis=0)


def create_interactive_comparison(
    *,
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    joints: NDArray[np.floating],
    sync: SyncedFrames,
    video_frames: NDArray[np.uint8] | None = None,
    video_info: VideoInfo | None = None,
    comparison_camera: PerspectiveCamera | None = None,
    comparison_camera_calibrated: bool = False,
    comparison_camera_label: str | None = None,
    comparison_margin_px: float = 16.0,
    joint_parents: tuple[int, ...] = SMPL_PARENTS,
    inplace_elev: float = 12.0,
    inplace_azim: float = -72.0,
    show_inplace_axes: bool = True,
    inplace_mesh_alpha: float = 0.30,
    world_up_axis: str = "y",
    world_forward_axis: str = "z",
):
    """Create a synchronized AVI/mesh comparison and mesh/skeleton viewer.

    With an AVI, ``comparison_canvas`` places the source frames beside a fixed
    SMPL world-frame rendering.  By default the display camera looks forward in
    the normalized x-left/y-up/+z-forward world and is fitted once to the full
    motion bounds.  A supplied calibrated camera is used without auto-fitting
    and may be labeled explicitly. ``skeleton_canvas`` is a separate rotatable
    in-place 3D view with the SMPL skeleton overlaid on a translucent surface.
    Without an AVI only the latter canvas is created.

    The video and mesh/skeleton canvases have independent play/frame controls.
    The comparison camera and principal point remain fixed for every frame, so
    root travel is preserved rather than hidden by display panning. Mouse
    rotation and zoom on the mesh/skeleton view persist while frames change
    because updates only replace geometry.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    try:
        import ipywidgets as widgets
    except ImportError as error:
        raise ImportError(
            "interactive notebook viewing requires ipywidgets and ipympl; "
            "install the project notebook extra"
        ) from error

    backend = matplotlib.get_backend().lower()
    if "ipympl" not in backend and "widget" not in backend:
        raise RuntimeError(
            "activate the Jupyter widget backend before creating the viewer "
            "(`%matplotlib widget`)"
        )

    points = _as_y_up_coordinates(
        vertices,
        world_up_axis=world_up_axis,
        world_forward_axis=world_forward_axis,
    )
    triangles = np.asarray(faces, dtype=np.int64)
    skeleton = _as_y_up_coordinates(
        joints,
        world_up_axis=world_up_axis,
        world_forward_axis=world_forward_axis,
    )
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("vertices must have shape (T, V, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if skeleton.ndim != 3 or skeleton.shape[2] != 3:
        raise ValueError("joints must have shape (T, J, 3)")
    if len(points) != len(skeleton) or len(points) != len(sync.timestamps):
        raise ValueError("surface, joints, and synchronization frame counts differ")
    if len(joint_parents) != skeleton.shape[1]:
        raise ValueError("joint_parents must contain one entry per joint")
    skeleton_edges = np.asarray(
        [(parent, child) for child, parent in enumerate(joint_parents) if parent >= 0],
        dtype=np.int64,
    )
    if np.any(skeleton_edges < 0) or np.any(skeleton_edges >= skeleton.shape[1]):
        raise ValueError("joint_parents contains an out-of-range joint index")
    if not all(np.isfinite(value) for value in (inplace_elev, inplace_azim)):
        raise ValueError("3D camera angles must be finite")
    if not np.isfinite(inplace_mesh_alpha) or not 0.0 <= inplace_mesh_alpha <= 1.0:
        raise ValueError("inplace_mesh_alpha must lie in [0, 1]")
    if not np.isfinite(comparison_margin_px) or comparison_margin_px < 0.0:
        raise ValueError("comparison_margin_px must be finite and non-negative")
    if comparison_camera_calibrated and comparison_camera is None:
        raise ValueError("a calibrated comparison requires comparison_camera")
    if comparison_camera_label is not None and not comparison_camera_label.strip():
        raise ValueError("comparison_camera_label must be non-empty when provided")
    video = None
    if video_frames is not None:
        if video_info is None:
            raise ValueError("video_info is required with video_frames")
        if len(video_frames) != len(points):
            raise ValueError("video and surface frame counts differ")
        video = np.asarray(video_frames)
        if video.ndim != 4 or video.shape[-1] not in (3, 4):
            raise ValueError("video_frames must have shape (T, H, W, 3 or 4)")
        if video.shape[1:3] != (video_info.height, video_info.width):
            raise ValueError("video frame dimensions differ from video_info")

    has_video = video is not None
    inplace_points, inplace_joints = _inplace_geometry(points, skeleton)
    display_camera = comparison_camera
    display_camera_label = comparison_camera_label
    if has_video:
        if display_camera is None:
            display_camera = _world_reference_camera(
                points,
                video_info.width,
                video_info.height,
            )
        if comparison_camera_calibrated:
            display_camera_label = display_camera_label or "SMPL · calibrated camera"
        else:
            display_camera = _fit_camera_to_viewport(
                display_camera,
                points,
                video_info.width,
                video_info.height,
                margin_px=comparison_margin_px,
            )
            display_camera_label = (
                display_camera_label or "SMPL · world-frame reference"
            )

    comparison_figure = None
    comparison_surface = None
    comparison_video_artist = None
    with plt.ioff():
        if has_video:
            width, height = video_info.width, video_info.height
            panel_height = 3.6
            panel_width = panel_height * width / height
            comparison_figure = plt.figure(
                figsize=(2.0 * panel_width, panel_height),
                constrained_layout=False,
            )
            comparison_figure.patch.set_facecolor("black")
            video_axis = comparison_figure.add_axes((0.0, 0.0, 0.5, 1.0))
            video_axis.set_axis_off()
            video_axis.set_facecolor("black")
            comparison_video_artist = video_axis.imshow(video[0], interpolation="nearest")
            video_axis.set_xlim(0, width)
            video_axis.set_ylim(height, 0)
            comparison_figure.text(
                0.012,
                0.965,
                "source AVI",
                ha="left",
                va="top",
                color="white",
                fontsize=9,
            )

            mesh_axis = comparison_figure.add_axes((0.5, 0.0, 0.5, 1.0))
            mesh_axis.set_axis_off()
            mesh_axis.set_facecolor("black")
            mesh_axis.set_xlim(0, width)
            mesh_axis.set_ylim(height, 0)
            mesh_axis.set_aspect("equal")
            projected, colors = _projected_triangles(
                points[0],
                triangles,
                display_camera,
                width,
                height,
                base_color=(0.38, 0.58, 0.74),
            )
            comparison_surface = PolyCollection(
                projected,
                facecolors=colors,
                edgecolors="none",
                antialiased=False,
            )
            mesh_axis.add_collection(comparison_surface)
            comparison_figure.text(
                0.512,
                0.965,
                display_camera_label,
                ha="left",
                va="top",
                color="white",
                fontsize=9,
            )

        skeleton_figure = plt.figure(figsize=(5.6, 5.2), constrained_layout=False)
        skeleton_figure.patch.set_facecolor("white")
        inplace_axis = skeleton_figure.add_axes(
            (0.07, 0.07, 0.86, 0.86), projection="3d"
        )
        _style_3d_axis(
            inplace_axis,
            inplace_points,
            elev=inplace_elev,
            azim=inplace_azim,
            show_axes=show_inplace_axes,
            dark_background=False,
        )
        inplace_surface = Poly3DCollection(
            inplace_points[0][triangles][:, :, [0, 2, 1]],
            facecolors=_surface_face_colors(
                inplace_points[0],
                triangles,
                alpha=inplace_mesh_alpha,
                base_color=(0.38, 0.58, 0.74),
            ),
            edgecolors="none",
            linewidth=0.0,
        )
        inplace_axis.add_collection3d(inplace_surface)
        first_joints = inplace_joints[0]
        skeleton_lines = []
        for parent, child in skeleton_edges:
            line = inplace_axis.plot(
                [first_joints[parent, 0], first_joints[child, 0]],
                [first_joints[parent, 2], first_joints[child, 2]],
                [first_joints[parent, 1], first_joints[child, 1]],
                color="#c84b31",
                linewidth=2.4,
            )[0]
            skeleton_lines.append(line)
        skeleton_points = inplace_axis.scatter(
            first_joints[:, 0],
            first_joints[:, 2],
            first_joints[:, 1],
            s=16,
            color="#c84b31",
            edgecolors="none",
            depthshade=False,
        )

    interval_ms = max(1, int(round(1000.0 / sync.playback_fps)))

    def playback_widgets(label: object):
        play_widget = widgets.Play(
            value=0,
            min=0,
            max=len(points) - 1,
            step=1,
            interval=interval_ms,
            description="Play",
        )
        slider_widget = widgets.IntSlider(
            value=0,
            min=0,
            max=len(points) - 1,
            step=1,
            description="Frame",
            continuous_update=False,
            layout=widgets.Layout(flex="1 1 auto", width="auto"),
        )
        controls_widget = widgets.HBox(
            (play_widget, slider_widget, label),
            layout=widgets.Layout(width="100%"),
        )
        link_widget = widgets.jslink(
            (play_widget, "value"),
            (slider_widget, "value"),
        )
        return play_widget, slider_widget, controls_widget, link_widget

    skeleton_time_label = widgets.HTML(value=_time_label(sync, 0, None))
    (
        skeleton_play,
        skeleton_frame_slider,
        skeleton_controls,
        skeleton_play_link,
    ) = playback_widgets(skeleton_time_label)

    def update_skeleton_frame(position: int) -> None:
        index = int(position)
        inplace_surface.set_verts(inplace_points[index][triangles][:, :, [0, 2, 1]])
        inplace_surface.set_facecolors(
            _surface_face_colors(
                inplace_points[index],
                triangles,
                alpha=inplace_mesh_alpha,
                base_color=(0.38, 0.58, 0.74),
            )
        )
        current_joints = inplace_joints[index]
        for line, (parent, child) in zip(skeleton_lines, skeleton_edges):
            line.set_data_3d(
                [current_joints[parent, 0], current_joints[child, 0]],
                [current_joints[parent, 2], current_joints[child, 2]],
                [current_joints[parent, 1], current_joints[child, 1]],
            )
        skeleton_points._offsets3d = (
            current_joints[:, 0],
            current_joints[:, 2],
            current_joints[:, 1],
        )
        skeleton_time_label.value = _time_label(sync, index, None)
        skeleton_figure.canvas.draw_idle()

    def on_skeleton_frame_change(change) -> None:
        if change.get("name") == "value":
            update_skeleton_frame(change["new"])

    skeleton_frame_slider.observe(on_skeleton_frame_change, names="value")

    comparison_play = None
    comparison_frame_slider = None
    comparison_controls = None
    comparison_play_link = None
    update_comparison_frame = None
    if has_video:
        comparison_time_label = widgets.HTML(value=_time_label(sync, 0, video_info))
        (
            comparison_play,
            comparison_frame_slider,
            comparison_controls,
            comparison_play_link,
        ) = playback_widgets(comparison_time_label)

        def update_comparison_frame(position: int) -> None:
            index = int(position)
            comparison_video_artist.set_data(video[index])
            projected, colors = _projected_triangles(
                points[index],
                triangles,
                display_camera,
                video_info.width,
                video_info.height,
                base_color=(0.38, 0.58, 0.74),
            )
            comparison_surface.set_verts(projected)
            comparison_surface.set_facecolors(colors)
            comparison_time_label.value = _time_label(sync, index, video_info)
            comparison_figure.canvas.draw_idle()

        def on_comparison_frame_change(change) -> None:
            if change.get("name") == "value":
                update_comparison_frame(change["new"])

        comparison_frame_slider.observe(on_comparison_frame_change, names="value")
    comparison_canvas = None
    if comparison_figure is not None:
        comparison_canvas = comparison_figure.canvas
        _configure_ipympl_canvas(
            comparison_canvas,
            toolbar_visible=False,
            resizable=False,
            capture_scroll=False,
        )
        comparison_canvas.draw()
    skeleton_canvas = skeleton_figure.canvas
    _configure_ipympl_canvas(
        skeleton_canvas,
        toolbar_visible=True,
        resizable=True,
        capture_scroll=True,
    )
    # Figures are built under ``ioff`` to avoid duplicate notebook output.
    # Force the first raster now so both top-level canvases have visible state.
    skeleton_canvas.draw()
    return InteractiveComparison(
        comparison_canvas=comparison_canvas,
        skeleton_canvas=skeleton_canvas,
        comparison_figure=comparison_figure,
        skeleton_figure=skeleton_figure,
        comparison_controls=comparison_controls,
        skeleton_controls=skeleton_controls,
        comparison_play=comparison_play,
        comparison_frame_slider=comparison_frame_slider,
        comparison_update_frame=update_comparison_frame,
        comparison_play_link=comparison_play_link,
        skeleton_play=skeleton_play,
        skeleton_frame_slider=skeleton_frame_slider,
        skeleton_update_frame=update_skeleton_frame,
        skeleton_play_link=skeleton_play_link,
    )


def render_comparison_mp4(
    *,
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    sync: SyncedFrames,
    camera: PerspectiveCamera,
    output_path: str | Path,
    video_frames: NDArray[np.uint8] | None = None,
    video_info: VideoInfo | None = None,
    joints: NDArray[np.floating] | None = None,
    joint_parents: tuple[int, ...] = SMPL_PARENTS,
    inplace_elev: float = 12.0,
    inplace_azim: float = -72.0,
    show_inplace_axes: bool = True,
    inplace_mesh_alpha: float = 0.38,
    mesh_size: tuple[int, int] = (320, 240),
    dpi: int = 80,
    bitrate: int = 2400,
    world_up_axis: str = "y",
    world_forward_axis: str = "z",
) -> Path:
    """Render an optional AVI, world mesh, and in-place mesh/skeleton to MP4.

    With an AVI the output contains three panels.  Without one it contains the
    world-perspective surface and the in-place 3D panel, so OpenCV is optional.
    """
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    points = _as_y_up_coordinates(
        vertices,
        world_up_axis=world_up_axis,
        world_forward_axis=world_forward_axis,
    )
    triangles = np.asarray(faces, dtype=np.int64)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("vertices must have shape (T, V, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if len(points) != len(sync.timestamps):
        raise ValueError("surface and synchronization frame counts differ")
    if not np.isfinite(inplace_elev) or not np.isfinite(inplace_azim):
        raise ValueError("in-place camera angles must be finite")
    if not np.isfinite(inplace_mesh_alpha) or not 0.0 <= inplace_mesh_alpha <= 1.0:
        raise ValueError("inplace_mesh_alpha must lie in [0, 1]")
    skeleton = (
        None
        if joints is None
        else _as_y_up_coordinates(
            joints,
            world_up_axis=world_up_axis,
            world_forward_axis=world_forward_axis,
        )
    )
    if skeleton is not None:
        if skeleton.ndim != 3 or skeleton.shape[2] != 3 or len(skeleton) != len(points):
            raise ValueError("joints must have shape (T, J, 3) and match the surface frames")
        if len(joint_parents) != skeleton.shape[1]:
            raise ValueError("joint_parents must contain one entry per joint")
        skeleton_edges = np.asarray(
            [(parent, child) for child, parent in enumerate(joint_parents) if parent >= 0],
            dtype=np.int64,
        )
        if np.any(skeleton_edges < 0) or np.any(skeleton_edges >= skeleton.shape[1]):
            raise ValueError("joint_parents contains an out-of-range joint index")
    else:
        skeleton_edges = None
    if video_frames is not None:
        if video_info is None:
            raise ValueError("video_info is required with video_frames")
        if len(video_frames) != len(points):
            raise ValueError("video and surface frame counts differ")
        width, height = video_info.width, video_info.height
    else:
        width, height = (int(mesh_size[0]), int(mesh_size[1]))
    if width <= 0 or height <= 0 or dpi <= 0:
        raise ValueError("render dimensions and dpi must be positive")

    has_video = video_frames is not None
    has_skeleton = skeleton is not None
    panel_count = 1 + int(has_video) + int(has_skeleton)
    fig = plt.figure(figsize=(panel_count * width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("black")

    panel_index = 0
    video_artist = None
    source_label = None
    if has_video:
        source_axis = fig.add_axes((0.0, 0.0, 1.0 / panel_count, 1.0))
        source_axis.set_axis_off()
        source_axis.set_facecolor("black")
        video_artist = source_axis.imshow(video_frames[0], interpolation="nearest")
        source_axis.set_xlim(0, width)
        source_axis.set_ylim(height, 0)
        source_label = fig.text(
            8 / (panel_count * width),
            1.0 - 6 / height,
            "source AVI",
            ha="left",
            va="top",
            color="white",
            fontsize=max(6, int(height / 32)),
        )
        panel_index += 1

    mesh_panel = panel_index
    mesh_axis = fig.add_axes(
        (mesh_panel / panel_count, 0.0, 1.0 / panel_count, 1.0)
    )
    mesh_axis.set_axis_off()
    mesh_axis.set_facecolor("black")
    mesh_axis.set_xlim(0, width)
    mesh_axis.set_ylim(height, 0)
    mesh_axis.set_aspect("equal")
    panel_index += 1

    inplace_axis = None
    inplace_surface = None
    skeleton_lines: list = []
    skeleton_points = None
    skeleton_label = None
    skeleton_display = None
    inplace_points = None
    if has_skeleton:
        skeleton_panel = panel_index
        horizontal_margin = 8 / (panel_count * width)
        vertical_margin = 8 / height
        inplace_axis = fig.add_axes(
            (
                skeleton_panel / panel_count + horizontal_margin,
                vertical_margin,
                1.0 / panel_count - 2.0 * horizontal_margin,
                1.0 - 2.0 * vertical_margin,
            ),
            projection="3d",
        )
        inplace_points, skeleton_display = _inplace_geometry(points, skeleton)
        _style_3d_axis(
            inplace_axis,
            inplace_points,
            elev=inplace_elev,
            azim=inplace_azim,
            show_axes=show_inplace_axes,
        )
        inplace_surface = Poly3DCollection(
            inplace_points[0][triangles][:, :, [0, 2, 1]],
            facecolor="#d6a27b",
            edgecolor="none",
            linewidth=0.0,
            alpha=inplace_mesh_alpha,
        )
        inplace_axis.add_collection3d(inplace_surface)
        first_joints = skeleton_display[0]
        for parent, child in skeleton_edges:
            line = inplace_axis.plot(
                [first_joints[parent, 0], first_joints[child, 0]],
                [first_joints[parent, 2], first_joints[child, 2]],
                [first_joints[parent, 1], first_joints[child, 1]],
                color="#ffe600",
                linewidth=1.8,
            )[0]
            skeleton_lines.append(line)
        skeleton_points = inplace_axis.scatter(
            first_joints[:, 0],
            first_joints[:, 2],
            first_joints[:, 1],
            s=8,
            color="#ffe600",
            edgecolors="none",
            depthshade=False,
        )
        skeleton_label = fig.text(
            (skeleton_panel * width + 8) / (panel_count * width),
            1.0 - 6 / height,
            "in-place mesh + 3D skeleton",
            ha="left",
            va="top",
            color="white",
            fontsize=max(6, int(height / 32)),
        )

    projected, colors = _projected_triangles(points[0], triangles, camera, width, height)
    surface = PolyCollection(
        projected,
        facecolors=colors,
        edgecolors="none",
        antialiased=False,
    )
    mesh_axis.add_collection(surface)
    label = fig.text(
        (mesh_panel * width + 8) / (panel_count * width),
        1.0 - 6 / height,
        _time_label(sync, 0, video_info),
        ha="left",
        va="top",
        color="white",
        fontsize=max(6, int(height / 32)),
    )

    def update(position: int):
        projected_frame, face_colors = _projected_triangles(
            points[position], triangles, camera, width, height
        )
        surface.set_verts(projected_frame)
        surface.set_facecolors(face_colors)
        if video_artist is not None:
            video_artist.set_data(video_frames[position])
        if skeleton_points is not None:
            inplace_surface.set_verts(
                inplace_points[position][triangles][:, :, [0, 2, 1]]
            )
            current_joints = skeleton_display[position]
            for line, (parent, child) in zip(skeleton_lines, skeleton_edges):
                line.set_data_3d(
                    [current_joints[parent, 0], current_joints[child, 0]],
                    [current_joints[parent, 2], current_joints[child, 2]],
                    [current_joints[parent, 1], current_joints[child, 1]],
                )
            skeleton_points._offsets3d = (
                current_joints[:, 0],
                current_joints[:, 2],
                current_joints[:, 1],
            )
        label.set_text(_time_label(sync, position, video_info))
        return tuple(
            item
            for item in (
                video_artist,
                skeleton_points,
                surface,
                inplace_surface,
                label,
                source_label,
                skeleton_label,
                *skeleton_lines,
            )
            if item is not None
        )

    movie = animation.FuncAnimation(
        fig,
        update,
        frames=len(points),
        interval=1000.0 / sync.playback_fps,
        blit=False,
    )
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() != ".mp4":
        plt.close(fig)
        raise ValueError("comparison output must use an .mp4 suffix")
    if not animation.writers.is_available("ffmpeg"):
        plt.close(fig)
        raise RuntimeError("comparison rendering requires ffmpeg")
    writer = animation.FFMpegWriter(fps=sync.playback_fps, bitrate=bitrate)
    movie.save(output, writer=writer, dpi=dpi)
    plt.close(fig)
    return output


def _inplace_geometry(vertices, joints):
    """Remove horizontal root travel while preserving pose and body height."""
    horizontal_root = np.asarray(joints[:, 0], dtype=np.float64).copy()
    horizontal_root[:, 1] = 0.0
    return (
        np.asarray(vertices, dtype=np.float64) - horizontal_root[:, None, :],
        np.asarray(joints, dtype=np.float64) - horizontal_root[:, None, :],
    )


def _style_3d_axis(
    axis,
    vertices,
    *,
    elev,
    azim,
    show_axes,
    dark_background=True,
):
    plotting = np.asarray(vertices, dtype=np.float64)[:, :, [0, 2, 1]].reshape(-1, 3)
    minimum = np.min(plotting, axis=0)
    maximum = np.max(plotting, axis=0)
    center = (minimum + maximum) / 2.0
    radius = max(float(np.max(maximum - minimum)) * 0.58, 0.25)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    # Leave room for coordinate labels when axes are visible.  With axes hidden,
    # use the tighter body-only framing.
    axis.set_box_aspect((1.0, 1.0, 1.0), zoom=1.15 if show_axes else 1.40)
    axis.set_proj_type("persp", focal_length=1.0)
    axis.view_init(elev=elev, azim=azim)
    foreground = "white" if dark_background else "black"
    tick_color = "#b8b8b8" if dark_background else "#4a4a4a"
    pane_color = (0.0, 0.0, 0.0, 1.0) if dark_background else (1.0, 1.0, 1.0, 1.0)
    edge_color = (
        (0.35, 0.35, 0.35, 1.0)
        if dark_background
        else (0.65, 0.65, 0.65, 1.0)
    )
    grid_color = (
        (0.35, 0.35, 0.35, 0.45)
        if dark_background
        else (0.72, 0.72, 0.72, 0.55)
    )
    axis.set_facecolor("black" if dark_background else "white")
    if not show_axes:
        axis.set_axis_off()
        return
    axis.set_xlabel("x left", color=foreground, fontsize=7, labelpad=1)
    axis.set_ylabel("z forward", color=foreground, fontsize=7, labelpad=1)
    axis.set_zlabel("y up", color=foreground, fontsize=7, labelpad=1)
    axis.tick_params(colors=tick_color, labelsize=6, pad=0)
    for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
        coordinate_axis.pane.set_facecolor(pane_color)
        coordinate_axis.pane.set_edgecolor(edge_color)
        coordinate_axis._axinfo["grid"]["color"] = grid_color


def _configure_ipympl_canvas(
    canvas,
    *,
    toolbar_visible: bool,
    resizable: bool,
    capture_scroll: bool,
) -> None:
    """Apply optional ipympl display properties across supported versions."""
    settings = {
        "toolbar_visible": toolbar_visible,
        "header_visible": False,
        "footer_visible": False,
        "resizable": resizable,
        "capture_scroll": capture_scroll,
    }
    for attribute, value in settings.items():
        if hasattr(canvas, attribute):
            setattr(canvas, attribute, value)


def _surface_face_colors(
    vertices,
    faces,
    *,
    alpha=1.0,
    base_color=(0.84, 0.58, 0.40),
):
    color = np.asarray(base_color, dtype=np.float64)
    if color.shape != (3,) or not np.all(np.isfinite(color)):
        raise ValueError("base_color must contain three finite RGB values")
    if np.any(color < 0.0) or np.any(color > 1.0):
        raise ValueError("base_color RGB values must lie in [0, 1]")
    world_triangles = np.asarray(vertices, dtype=np.float64)[faces]
    normals = np.cross(
        world_triangles[:, 1] - world_triangles[:, 0],
        world_triangles[:, 2] - world_triangles[:, 0],
    )
    normal_length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(normal_length, 1.0e-12)
    light = _normalize(np.array([-0.3, 0.8, 0.5]), "render light")
    intensity = 0.52 + 0.48 * np.abs(normals @ light)
    rgb = np.clip(intensity[:, None] * color[None, :], 0.0, 1.0)
    return np.column_stack((rgb, np.full(len(rgb), float(alpha))))


def _world_reference_camera(
    vertices: NDArray[np.floating],
    width: int,
    height: int,
) -> PerspectiveCamera:
    """Create one fixed +Z-looking camera for a complete y-up motion."""
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("vertices must be finite with shape (T, V, 3)")
    if width <= 0 or height <= 0:
        raise ValueError("reference dimensions must be positive")
    minimum = np.min(points, axis=(0, 1))
    maximum = np.max(points, axis=(0, 1))
    center = 0.5 * (minimum + maximum)
    maximum_span = float(np.max(maximum - minimum))
    distance = max(1.0, 1.5 * maximum_span)
    position = center.copy()
    position[2] = minimum[2] - distance
    return PerspectiveCamera(
        position=position,
        target=center,
        world_up=np.asarray([0.0, 1.0, 0.0]),
        focal_px=0.9 * min(width, height),
        reference_size=(width, height),
    )


def _fit_camera_to_viewport(
    camera: PerspectiveCamera,
    vertices: NDArray[np.floating],
    width: int,
    height: int,
    *,
    margin_px: float,
) -> PerspectiveCamera:
    """Apply one static focal/principal adjustment that frames every vertex."""
    if width <= 0 or height <= 0:
        raise ValueError("render dimensions must be positive")
    maximum_margin = 0.5 * min(width - 1, height - 1)
    if margin_px >= maximum_margin:
        raise ValueError("comparison_margin_px leaves no visible viewport")
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("vertices must have shape (T, V, 3)")
    pixels, depth = camera.project(points.reshape(-1, 3), width, height)
    visible = depth > camera.near_clip
    if not np.any(visible):
        raise ValueError("comparison camera has no vertices in front of it")
    visible_pixels = pixels[visible]
    minimum = np.min(visible_pixels, axis=0)
    maximum = np.max(visible_pixels, axis=0)
    span = maximum - minimum
    available = np.asarray(
        [width - 1.0 - 2.0 * margin_px, height - 1.0 - 2.0 * margin_px],
        dtype=np.float64,
    )
    positive_span = np.maximum(span, 1.0e-12)
    focal_scale = min(1.0, float(np.min(available / positive_span)))

    reference_width, reference_height = camera.reference_size
    render_scale = np.asarray(
        [width / reference_width, height / reference_height],
        dtype=np.float64,
    )
    if camera.principal_px is None:
        principal = np.asarray([(width - 1) / 2.0, (height - 1) / 2.0])
    else:
        principal = np.asarray(camera.principal_px, dtype=np.float64) * render_scale
    fitted_minimum = principal + focal_scale * (minimum - principal)
    fitted_maximum = principal + focal_scale * (maximum - principal)
    lower_shift = margin_px - fitted_minimum
    upper_shift = (
        np.asarray([width - 1.0 - margin_px, height - 1.0 - margin_px])
        - fitted_maximum
    )
    shift = np.maximum(lower_shift, np.minimum(np.zeros(2), upper_shift))
    fitted_principal = principal + shift
    return replace(
        camera,
        focal_px=camera.focal_px * focal_scale,
        principal_px=tuple((fitted_principal / render_scale).tolist()),
    )


def _projected_triangles(
    vertices,
    faces,
    camera,
    width,
    height,
    *,
    base_color=(0.84, 0.58, 0.40),
):
    pixels, depth = camera.project(vertices, width, height)
    valid = np.all(depth[faces] > camera.near_clip, axis=1)
    visible_faces = faces[valid]
    if len(visible_faces) == 0:
        return np.empty((0, 3, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    order = np.argsort(np.mean(depth[visible_faces], axis=1))[::-1]
    colors = _surface_face_colors(vertices, visible_faces, base_color=base_color)
    return pixels[visible_faces][order], colors[order]


def _time_label(sync: SyncedFrames, position: int, video_info: VideoInfo | None) -> str:
    seconds = sync.timestamps[position]
    motion_index = int(sync.motion_indices[position])
    if video_info is None or sync.video_indices is None:
        return f"SMPL {motion_index}  |  {seconds:.2f} s"
    video_index = int(sync.video_indices[position])
    return f"AVI {video_index}  |  SMPL {motion_index}  |  {seconds:.2f} s"


def _motion_timestamps(sequence: AMASSSequence) -> NDArray[np.float64]:
    times = np.asarray(sequence.times, dtype=np.float64)
    if times.shape != (sequence.frame_count,) or not np.all(np.isfinite(times)):
        raise ValueError("sequence times must be finite and contain one value per frame")
    return times


def _as_y_up_coordinates(
    values,
    *,
    world_up_axis: str,
    world_forward_axis: str,
) -> NDArray[np.float64]:
    """Normalize supported archive worlds to x-left/y-up/+z-forward."""

    points = np.asarray(values, dtype=np.float64)
    convention = (str(world_up_axis).lower(), str(world_forward_axis).lower())
    if convention == ("y", "z"):
        return points.copy()
    if convention == ("z", "-y"):
        return np.stack((points[..., 0], points[..., 2], -points[..., 1]), axis=-1)
    raise ValueError(
        "world axes must be y-up/+z-forward or z-up/-y-forward with x-left"
    )


def _nearest_indices(source_times, requested_times):
    right = np.searchsorted(source_times, requested_times, side="left")
    right = np.clip(right, 0, len(source_times) - 1)
    left = np.maximum(right - 1, 0)
    choose_left = np.abs(source_times[left] - requested_times) <= np.abs(
        source_times[right] - requested_times
    )
    return np.where(choose_left, left, right).astype(np.int64)


def _npz_string_metadata(path: Path) -> dict[str, str]:
    fields = (
        "source_avi",
        "source_motion",
        "source_amc",
        "source_sequence",
        "source_sequence_id",
        "profile",
        "retarget_profile",
    )
    result: dict[str, str] = {}
    with np.load(path, allow_pickle=False) as archive:
        for field in fields:
            if field not in archive:
                continue
            value = np.asarray(archive[field])
            if value.ndim != 0:
                continue
            scalar = value.item()
            if isinstance(scalar, bytes):
                scalar = scalar.decode("utf-8")
            text = str(scalar).strip()
            if text:
                result[field] = text
    return result


def _resolve_metadata_path(value: str, repository_root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (repository_root / path).resolve()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _vector3(value, name):
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values")
    return vector.copy()


def _normalize(value, name):
    vector = np.asarray(value, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length < 1.0e-12:
        raise ValueError(f"{name} is degenerate")
    return vector / length


def _import_cv2():
    try:
        import cv2
    except ImportError as error:
        raise ImportError(
            "reading an AVI requires OpenCV (`python -m pip install opencv-python-headless`)"
        ) from error
    return cv2
