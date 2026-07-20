# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""YAML skeleton profile loading and target evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .geometry import root_frame_from_landmarks

# Canonical indices and dataset-facing aliases resolve to the same base-SMPL
# joints. Profiles can remain readable without changing the output pose layout.
SMPL_JOINT_INDEX: dict[str, int] = {
    "pelvis": 0,
    "left_hip": 1,
    "right_hip": 2,
    "spine1": 3,
    "left_knee": 4,
    "right_knee": 5,
    "spine2": 6,
    "left_ankle": 7,
    "right_ankle": 8,
    "spine3": 9,
    "left_foot": 10,
    "right_foot": 11,
    "neck": 12,
    "left_collar": 13,
    "right_collar": 14,
    "head": 15,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
    "left_hand_end_effector": 22,
    "right_hand_end_effector": 23,
    # RT-Pose-style aliases.
    "Pelvis": 0,
    "Left_Hip": 1,
    "Right_Hip": 2,
    "Left_Knee": 4,
    "Right_Knee": 5,
    "Left_Ankle": 7,
    "Right_Ankle": 8,
    "Thorax": 12,
    "Head": 15,
    "Left_Shoulder": 16,
    "Right_Shoulder": 17,
    "Left_Elbow": 18,
    "Right_Elbow": 19,
    "Left_Wrist": 20,
    "Right_Wrist": 21,
}


@dataclass(frozen=True)
class CoordinateTransform:
    """Axis permutation and signs mapping source points into SMPL coordinates."""

    axes: tuple[int, int, int]
    signs: tuple[float, float, float]


@dataclass(frozen=True)
class SourceOp:
    """Declarative operation used to construct one target from source joints."""

    kind: str
    joint: str | None = None
    joints: tuple[str, ...] = ()
    t: float | None = None
    scale: float | None = None


@dataclass(frozen=True)
class SmplOp:
    """Declarative operation used to construct one target from SMPL geometry."""

    kind: str
    joint: str | None = None
    joints: tuple[str, ...] = ()
    t: float | None = None
    scale: float | None = None
    vertex: int | None = None


@dataclass(frozen=True)
class SkeletonTarget:
    """Named correspondence between a source construction and an SMPL target."""

    name: str
    source: SourceOp
    smpl: SmplOp


@dataclass(frozen=True)
class RootInitialization:
    """Target landmarks defining pelvis position and a right-handed root frame."""

    pelvis: str
    up: tuple[str, str]
    left_pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class NeutralAngleTerm:
    """Weighted target joint angle used to rank neutral shape-fitting frames."""

    name: str
    joints: tuple[str, str, str]
    degrees: float
    weight: float


@dataclass(frozen=True)
class ShapeFrameSelection:
    """Reviewed policy selecting source frames for subject shape estimation."""

    mode: str
    max_frames: int | None
    frames: dict[str, tuple[str, ...]]
    angle_terms: tuple[NeutralAngleTerm, ...]


@dataclass(frozen=True)
class VectorAlignment:
    """Weighted direction constraint between two semantic fitting targets."""

    name: str
    start: str
    end: str
    weight: float


@dataclass(frozen=True)
class FitDefaults:
    """Profile-provided optimizer iteration and objective defaults."""

    shape_iterations: int
    pose_iterations: int
    pose_weights: dict[str, float]


@dataclass(frozen=True)
class PoseAnalysis:
    """Profile-selected quality analysis applied around positional pose fitting."""

    enabled: bool
    side_swap_detection: bool
    camera_horizontal_axis: int
    side_profile_max_shoulder_projection_ratio: float
    side_profile_bbox_width_ratio: float
    side_swap_vposer_energy_margin: float


@dataclass(frozen=True)
class VisualizationReferenceCamera:
    """Uncalibrated fixed camera used only for profile-default visualization."""

    frame: str
    calibrated: bool
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    focal_px: float
    principal_px: tuple[float, float] | None
    reference_size: tuple[int, int]
    near_clip: float


@dataclass(frozen=True)
class RobustFitting:
    """Generic handling of noisy positional targets during pose fitting."""

    isolated_target_weight: float
    max_downweighted_run: int
    temporal_gap_factor: float


@dataclass(frozen=True)
class BadFrameLimbBounds:
    """Per-limb and default ratio bounds used for frame diagnosis."""

    default: tuple[float, float]
    exclude: frozenset[str]
    limbs: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class DatasetProfile:
    """Loader, grouping, layout, and capture-rate settings for one dataset."""

    loader: str
    subject_groups: dict[str, tuple[str, ...]]
    filename_regex: str | None = None
    subject_from: str | None = None
    frame_rate: float | None = None
    layouts: dict[int, str] | None = None


@dataclass(frozen=True)
class SkeletonProfile:
    """Fully validated dataset-to-base-SMPL fitting specification."""

    name: str
    path: Path
    dataset: DatasetProfile
    joint_names: tuple[str, ...]
    coordinate_transform: CoordinateTransform
    source_edges: tuple[tuple[str, str, str], ...]
    shape_limb_edges: tuple[tuple[str, str, str], ...]
    symmetric_limb_pairs: tuple[tuple[str, str], ...]
    targets: tuple[SkeletonTarget, ...]
    root_initialization: RootInitialization
    shape_frame_selection: ShapeFrameSelection
    vector_alignments: tuple[VectorAlignment, ...]
    fit_defaults: FitDefaults
    pose_analysis: PoseAnalysis
    visualization_reference_camera: VisualizationReferenceCamera | None
    robust_fitting: RobustFitting
    keypoint_weights: dict[str, float]
    bad_frame_limb_bounds: BadFrameLimbBounds
    fixed_smpl_joints: tuple[int, ...]

    @property
    def joint_index(self) -> dict[str, int]:
        """Map each source joint name to its array index."""

        return {name: idx for idx, name in enumerate(self.joint_names)}

    @property
    def target_names(self) -> tuple[str, ...]:
        """Return semantic fitting target names in profile order."""

        return tuple(target.name for target in self.targets)

    @property
    def target_index(self) -> dict[str, int]:
        """Map each semantic fitting target name to its array index."""

        return {name: idx for idx, name in enumerate(self.target_names)}


class ProfileError(ValueError):
    """Raised when a YAML profile is invalid."""


def load_profile(path: str | Path) -> SkeletonProfile:
    """Load and validate a YAML skeleton profile.

    Args:
        path: YAML profile path.

    Returns:
        A validated immutable profile ready for loading and fitting data.

    Raises:
        ProfileError: If the YAML structure or any referenced joint, target,
            coordinate transform, bound, or option is invalid.
    """

    # Import YAML lazily so AMASS validation and other lightweight utilities do
    # not require the optional parser at module import time.
    import yaml

    profile_path = Path(path)
    raw = yaml.safe_load(profile_path.read_text())
    if not isinstance(raw, dict):
        raise ProfileError(f"{profile_path}: profile root must be a mapping")
    return _parse_profile(raw, profile_path)


def transform_points(profile: SkeletonProfile, points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform source points into the profile's right-handed SMPL frame.

    The final dimension must contain xyz coordinates. Leading dimensions are
    preserved in the returned ``float64`` array.
    """

    arr = np.asarray(points, dtype=np.float64)
    # Axis permutation plus sign changes is intentionally less expressive than a
    # free matrix: it captures reviewed coordinate conventions without scaling.
    return arr[..., list(profile.coordinate_transform.axes)] * np.asarray(profile.coordinate_transform.signs)


def evaluate_source_targets(profile: SkeletonProfile, source_joints: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate semantic fitting targets from source skeleton coordinates.

    Args:
        profile: Validated target construction and coordinate mapping.
        source_joints: Array ending in shape ``(J, 3)`` in source coordinates.

    Returns:
        Target points ending in shape ``(K, 3)`` in SMPL coordinates.
    """

    source = np.asarray(source_joints, dtype=np.float64)
    if source.shape[-2:] != (len(profile.joint_names), 3):
        raise ValueError(
            f"profile {profile.name!r} expected source joints (*, {len(profile.joint_names)}, 3), got {source.shape}"
        )
    # Construct semantic targets in source coordinates first, then apply one
    # common source-to-SMPL coordinate transform.
    points = [_eval_source_op(profile, source, target.source) for target in profile.targets]
    return transform_points(profile, np.stack(points, axis=-2))


def evaluate_smpl_targets_torch(profile: SkeletonProfile, smpl_joints, vertices):
    """Evaluate profile targets from batched torch SMPL joints and vertices.

    The returned tensor has shape ``(T, K, 3)`` and retains the input autograd
    graph for pose and shape optimization.
    """

    import torch

    # Mirror the NumPy evaluator exactly while retaining autograd for fitting.
    points = []
    for target in profile.targets:
        op = target.smpl
        if op.kind == "joint":
            points.append(smpl_joints[:, _smpl_joint_index(op.joint)])
        elif op.kind in {"midpoint", "lerp", "extrapolate", "hip_midpoint"}:
            points.append(_eval_smpl_op_torch(smpl_joints, op))
        elif op.kind == "mesh_vertex":
            if op.vertex is None:
                raise ValueError(f"target {target.name!r} missing mesh vertex index")
            points.append(vertices[:, op.vertex])
        else:
            raise ValueError(f"unsupported SMPL target kind {op.kind!r}")
    return torch.stack(points, dim=1)


def evaluate_smpl_targets_numpy(
    profile: SkeletonProfile,
    smpl_joints: NDArray[np.float64],
    vertices: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Evaluate profile targets from NumPy SMPL joints and optional vertices.

    Leading dimensions are preserved. ``vertices`` is required only when a
    profile target uses a mesh vertex rather than a body joint construction.
    """

    pts = np.asarray(smpl_joints, dtype=np.float64)
    points = []
    for target in profile.targets:
        op = target.smpl
        if op.kind == "joint":
            points.append(pts[..., _smpl_joint_index(op.joint), :])
        elif op.kind in {"midpoint", "lerp", "extrapolate", "hip_midpoint"}:
            points.append(_eval_smpl_op_numpy(pts, op))
        elif op.kind == "mesh_vertex":
            if vertices is None or op.vertex is None:
                raise ValueError(f"target {target.name!r} requires vertices")
            points.append(np.asarray(vertices, dtype=np.float64)[..., op.vertex, :])
        else:
            raise ValueError(f"unsupported SMPL target kind {op.kind!r}")
    return np.stack(points, axis=-2)


def root_frame_from_targets(profile: SkeletonProfile, target_points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Construct the initial 3x3 SMPL root frame from profile target landmarks.

    Columns represent subject-left, up, and facing directions expressed in the
    transformed SMPL coordinate system.
    """

    pts = np.asarray(target_points, dtype=np.float64)
    index = profile.target_index
    root = profile.root_initialization
    # Profiles name anatomical landmarks; the geometry helper owns the common
    # right-handed x-left/y-up/z-facing frame construction.
    return root_frame_from_landmarks(
        pts[index[root.up[0]]],
        pts[index[root.up[1]]],
        tuple((pts[index[right]], pts[index[left]]) for right, left in root.left_pairs),
    )


def _parse_profile(raw: dict[str, Any], path: Path) -> SkeletonProfile:
    name = _required_str(raw, "name", path)
    joint_names = _parse_joint_names(raw, path)
    _validate_unique(joint_names, path, "joint_names")
    joint_set = set(joint_names)

    transform_raw = _required_mapping(raw, "coordinate_transform", path)
    try:
        axes = tuple(int(value) for value in _required_list(transform_raw, "axes", path, "coordinate_transform"))
        signs = tuple(float(value) for value in _required_list(transform_raw, "signs", path, "coordinate_transform"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProfileError(f"{path}: coordinate_transform axes and signs must be numeric") from exc
    if sorted(axes) != [0, 1, 2]:
        raise ProfileError(f"{path}: coordinate_transform.axes must be a 3D permutation")
    if len(signs) != 3 or any(not np.isfinite(sign) or sign not in {-1.0, 1.0} for sign in signs):
        raise ProfileError(f"{path}: coordinate_transform.signs must be three finite values, each +1 or -1")
    # Materialize the declarative permutation/sign rule solely to verify it is a
    # proper rotation and cannot introduce a reflection.
    transform = np.zeros((3, 3), dtype=np.float64)
    transform[np.arange(3), axes] = signs
    determinant = float(np.linalg.det(transform))
    if not np.allclose(transform @ transform.T, np.eye(3), atol=1e-12) or not np.isclose(
        determinant, 1.0, atol=1e-12
    ):
        raise ProfileError(
            f"{path}: coordinate_transform must be a proper rotation with determinant +1, got {determinant:g}"
        )

    source_edges = _parse_edges(raw, "source_edges", joint_set, path)
    shape_edges = _parse_edges(raw, "shape_limb_edges", set(), path, validate_joints=False)
    symmetric_pairs = _parse_pairs(raw, "symmetric_limb_pairs", path)
    shape_names = {name for name, _, _ in shape_edges}
    for left, right in symmetric_pairs:
        if left not in shape_names or right not in shape_names:
            raise ProfileError(f"{path}: symmetric limb pair {left!r}, {right!r} must reference shape_limb_edges")

    # Parse all targets before validating edges, root initialization, and weights
    # because those sections reference target names rather than source joints.
    targets = tuple(_parse_target(item, joint_set, path, idx) for idx, item in enumerate(_required_list(raw, "targets", path)))
    _validate_unique([target.name for target in targets], path, "targets.name")
    target_names = {target.name for target in targets}
    for _, start, end in shape_edges:
        if start not in target_names or end not in target_names:
            raise ProfileError(f"{path}: shape limb edge {start!r}->{end!r} must reference targets")

    root_raw = _required_mapping(raw, "root_initialization", path)
    root = RootInitialization(
        pelvis=_required_str(root_raw, "pelvis", path, "root_initialization"),
        up=tuple(_required_list(root_raw, "up", path, "root_initialization")),  # type: ignore[arg-type]
        left_pairs=tuple(tuple(pair) for pair in _required_list(root_raw, "left_pairs", path, "root_initialization")),  # type: ignore[arg-type]
    )
    _validate_root(root, target_names, path)
    shape_frame_selection = _parse_shape_frame_selection(raw, target_names, path)
    vector_alignments = _parse_vector_alignments(raw, target_names, path)
    fit_defaults = _parse_fit_defaults(raw, path)
    pose_analysis = parse_pose_analysis(raw, path)
    visualization_reference_camera = parse_visualization_reference_camera(raw, path)
    robust_fitting = _parse_robust_fitting(raw, path)

    # Require exactly one positive weight per target; silent defaults would make
    # profile typos scientifically hard to detect.
    weights = {str(key): float(value) for key, value in _required_mapping(raw, "keypoint_weights", path).items()}
    missing_weights = target_names - set(weights)
    if missing_weights:
        raise ProfileError(f"{path}: keypoint_weights missing targets {sorted(missing_weights)}")
    unknown_weights = set(weights) - target_names
    if unknown_weights:
        raise ProfileError(f"{path}: keypoint_weights references unknown targets {sorted(unknown_weights)}")
    for key, value in weights.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ProfileError(f"{path}: keypoint_weights.{key} must be positive")

    bounds_raw = _required_mapping(raw, "bad_frame_limb_bounds", path)
    default_bounds = tuple(float(value) for value in _required_list(bounds_raw, "default", path, "bad_frame_limb_bounds"))
    _validate_bounds(default_bounds, path, "bad_frame_limb_bounds.default")
    limbs_raw = bounds_raw.get("limbs", {})
    if not isinstance(limbs_raw, dict):
        raise ProfileError(f"{path}: bad_frame_limb_bounds.limbs must be a mapping")
    limb_bounds = {
        str(key): tuple(float(v) for v in value)
        for key, value in limbs_raw.items()
    }
    for key, value in limb_bounds.items():
        _validate_bounds(value, path, f"bad_frame_limb_bounds.limbs.{key}")
    exclude_raw = bounds_raw.get("exclude", [])
    if not isinstance(exclude_raw, list):
        raise ProfileError(f"{path}: bad_frame_limb_bounds.exclude must be a list")
    exclude = frozenset(str(value) for value in exclude_raw)
    # Bounds operate only on source edges whose endpoints are evaluated targets;
    # raw-only topology cannot be diagnosed from fitted target arrays.
    diagnostic_limb_names = {
        name
        for name, start, end in source_edges
        if start in target_names and end in target_names
    }
    unknown_limb_refs = (set(limb_bounds) | set(exclude)) - diagnostic_limb_names
    if unknown_limb_refs:
        raise ProfileError(
            f"{path}: bad_frame_limb_bounds references unknown diagnostic limbs {sorted(unknown_limb_refs)}"
        )
    bad_bounds = BadFrameLimbBounds(
        default=(default_bounds[0], default_bounds[1]),
        exclude=exclude,
        limbs={key: (value[0], value[1]) for key, value in limb_bounds.items()},
    )

    dataset_raw = _required_mapping(raw, "dataset", path)
    try:
        frame_rate = (
            float(dataset_raw["frame_rate"])
            if "frame_rate" in dataset_raw
            else None
        )
    except (TypeError, ValueError) as exc:
        raise ProfileError(f"{path}: dataset.frame_rate must be a positive number") from exc
    if frame_rate is not None and (
        not np.isfinite(frame_rate) or frame_rate <= 0.0
    ):
        raise ProfileError(f"{path}: dataset.frame_rate must be a positive number")
    # Loader-specific options remain declarative so dataset ingestion can be
    # selected entirely by the reviewed profile.
    dataset = DatasetProfile(
        loader=_required_str(dataset_raw, "loader", path, "dataset"),
        subject_groups={
            str(key): tuple(str(item) for item in value)
            for key, value in dict(dataset_raw.get("subject_groups", {})).items()
        },
        filename_regex=dataset_raw.get("filename_regex"),
        subject_from=dataset_raw.get("subject_from"),
        frame_rate=frame_rate,
        layouts={int(k): str(v) for k, v in dict(dataset_raw.get("layouts", {})).items()} or None,
    )

    fixed = _parse_fixed_smpl_joints(raw, path)
    return SkeletonProfile(
        name=name,
        path=path,
        dataset=dataset,
        joint_names=joint_names,
        coordinate_transform=CoordinateTransform(axes=axes, signs=signs),
        source_edges=source_edges,
        shape_limb_edges=shape_edges,
        symmetric_limb_pairs=symmetric_pairs,
        targets=targets,
        root_initialization=root,
        shape_frame_selection=shape_frame_selection,
        vector_alignments=vector_alignments,
        fit_defaults=fit_defaults,
        pose_analysis=pose_analysis,
        visualization_reference_camera=visualization_reference_camera,
        robust_fitting=robust_fitting,
        keypoint_weights=weights,
        bad_frame_limb_bounds=bad_bounds,
        fixed_smpl_joints=fixed,
    )


def parse_visualization_reference_camera(
    raw: dict[str, Any],
    path: Path,
) -> VisualizationReferenceCamera | None:
    """Parse an optional profile-owned, explicitly uncalibrated display camera."""

    visualization = raw.get("visualization")
    if visualization is None:
        return None
    if not isinstance(visualization, dict):
        raise ProfileError(f"{path}: visualization must be a mapping")
    value = visualization.get("reference_camera")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ProfileError(
            f"{path}: visualization.reference_camera must be a mapping"
        )
    known = {
        "frame",
        "calibrated",
        "position",
        "target",
        "up",
        "focal_px",
        "principal_px",
        "reference_size",
        "near_clip",
    }
    unknown = sorted(set(value) - known)
    if unknown:
        raise ProfileError(
            f"{path}: visualization.reference_camera contains unknown fields {unknown}"
        )

    frame = value.get("frame")
    if frame != "model_world":
        raise ProfileError(
            f"{path}: visualization.reference_camera.frame must be model_world"
        )
    calibrated = value.get("calibrated")
    if calibrated is not False:
        raise ProfileError(
            f"{path}: profile reference cameras must declare calibrated: false"
        )

    def vector(field: str, size: int) -> tuple[float, ...]:
        raw_vector = value.get(field)
        if isinstance(raw_vector, (str, bytes)):
            raise ProfileError(
                f"{path}: visualization.reference_camera.{field} must contain "
                f"{size} finite numbers"
            )
        try:
            array = np.asarray(raw_vector, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ProfileError(
                f"{path}: visualization.reference_camera.{field} must contain "
                f"{size} finite numbers"
            ) from exc
        if array.shape != (size,) or not np.all(np.isfinite(array)):
            raise ProfileError(
                f"{path}: visualization.reference_camera.{field} must contain "
                f"{size} finite numbers"
            )
        return tuple(float(item) for item in array)

    position = vector("position", 3)
    target = vector("target", 3)
    up = vector("up", 3)
    if np.linalg.norm(np.subtract(target, position)) < 1.0e-9:
        raise ProfileError(
            f"{path}: visualization.reference_camera position and target must differ"
        )
    if np.linalg.norm(up) < 1.0e-9:
        raise ProfileError(
            f"{path}: visualization.reference_camera.up must be nonzero"
        )
    forward = np.subtract(target, position)
    if np.linalg.norm(np.cross(forward, up)) < 1.0e-9:
        raise ProfileError(
            f"{path}: visualization.reference_camera.up must not be parallel "
            "to the viewing direction"
        )

    focal_px = _finite_float(
        value.get("focal_px"),
        path,
        "visualization.reference_camera.focal_px",
    )
    if focal_px <= 0.0:
        raise ProfileError(
            f"{path}: visualization.reference_camera.focal_px must be positive"
        )
    size_value = value.get("reference_size")
    if (
        not isinstance(size_value, (list, tuple))
        or len(size_value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in size_value)
        or any(item <= 0 for item in size_value)
    ):
        raise ProfileError(
            f"{path}: visualization.reference_camera.reference_size must contain "
            "two positive integers"
        )
    reference_size = (int(size_value[0]), int(size_value[1]))
    principal_px = (
        vector("principal_px", 2)
        if "principal_px" in value and value["principal_px"] is not None
        else None
    )
    near_clip = _finite_float(
        value.get("near_clip", 1.0e-3),
        path,
        "visualization.reference_camera.near_clip",
    )
    if near_clip <= 0.0:
        raise ProfileError(
            f"{path}: visualization.reference_camera.near_clip must be positive"
        )
    return VisualizationReferenceCamera(
        frame=frame,
        calibrated=calibrated,
        position=position,  # type: ignore[arg-type]
        target=target,  # type: ignore[arg-type]
        up=up,  # type: ignore[arg-type]
        focal_px=focal_px,
        principal_px=principal_px,  # type: ignore[arg-type]
        reference_size=reference_size,
        near_clip=near_clip,
    )


def _parse_shape_frame_selection(raw: dict[str, Any], target_names: set[str], path: Path) -> ShapeFrameSelection:
    value = raw.get("shape_frame_selection")
    if value is None:
        return ShapeFrameSelection(mode="all", max_frames=None, frames={}, angle_terms=())
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: shape_frame_selection must be a mapping")

    mode = str(value.get("mode", "all"))
    if mode not in {"all", "frame_ids", "neutral_pose"}:
        raise ProfileError(f"{path}: shape_frame_selection.mode must be all, frame_ids, or neutral_pose")

    max_frames = value.get("max_frames")
    if max_frames is not None:
        max_frames = int(max_frames)
        if max_frames <= 0:
            raise ProfileError(f"{path}: shape_frame_selection.max_frames must be positive")

    frames_raw = value.get("frames", {})
    if frames_raw is None:
        frames_raw = {}
    if not isinstance(frames_raw, dict):
        raise ProfileError(f"{path}: shape_frame_selection.frames must map sequence ids to frame id lists")
    frames = {
        str(sequence_id): tuple(str(frame_id) for frame_id in frame_ids)
        for sequence_id, frame_ids in frames_raw.items()
    }
    for sequence_id, frame_ids in frames.items():
        if not frame_ids:
            raise ProfileError(f"{path}: shape_frame_selection.frames.{sequence_id} must not be empty")

    angle_terms = tuple(_parse_neutral_angle_term(item, target_names, path, idx) for idx, item in enumerate(value.get("angle_terms", [])))

    if mode == "frame_ids" and not frames:
        raise ProfileError(f"{path}: shape_frame_selection.frames is required when mode is frame_ids")
    if mode == "neutral_pose":
        # Neutral selection needs both a limit and an explicit scoring recipe;
        # otherwise every frame would tie and source order would decide shape.
        if max_frames is None:
            raise ProfileError(f"{path}: shape_frame_selection.max_frames is required when mode is neutral_pose")
        if not angle_terms:
            raise ProfileError(f"{path}: shape_frame_selection.angle_terms is required when mode is neutral_pose")

    return ShapeFrameSelection(mode=mode, max_frames=max_frames, frames=frames, angle_terms=angle_terms)


def _parse_fit_defaults(raw: dict[str, Any], path: Path) -> FitDefaults:
    value = raw.get("fit_defaults", {})
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: fit_defaults must be a mapping")
    shape_iterations = int(value.get("shape_iterations", 300))
    pose_iterations = int(value.get("pose_iterations", 250))
    if shape_iterations <= 0:
        raise ProfileError(f"{path}: fit_defaults.shape_iterations must be positive")
    if pose_iterations <= 0:
        raise ProfileError(f"{path}: fit_defaults.pose_iterations must be positive")
    pose_weights_raw = value.get("pose_weights", {})
    if not isinstance(pose_weights_raw, dict):
        raise ProfileError(f"{path}: fit_defaults.pose_weights must be a mapping")
    # Import lazily to keep profile parsing lightweight while sharing the exact
    # canonical objective names with the fitter and CLI.
    from .pose_fit import DEFAULT_POSE_WEIGHTS

    unknown = set(pose_weights_raw) - set(DEFAULT_POSE_WEIGHTS)
    if unknown:
        raise ProfileError(
            f"{path}: fit_defaults.pose_weights contains unknown weights {sorted(unknown)}"
        )
    pose_weights = {
        str(name): _finite_float(
            value,
            path,
            f"fit_defaults.pose_weights.{name}",
        )
        for name, value in pose_weights_raw.items()
    }
    negative = sorted(name for name, weight in pose_weights.items() if weight < 0.0)
    if negative:
        raise ProfileError(
            f"{path}: fit_defaults.pose_weights must be non-negative; invalid {negative}"
        )
    return FitDefaults(
        shape_iterations=shape_iterations,
        pose_iterations=pose_iterations,
        pose_weights=pose_weights,
    )


def _parse_robust_fitting(raw: dict[str, Any], path: Path) -> RobustFitting:
    """Parse generic outlier and temporal segmentation controls."""

    value = raw.get("robust_fitting", {})
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: robust_fitting must be a mapping")
    isolated_target_weight = _finite_float(
        value.get("isolated_target_weight", 0.15),
        path,
        "robust_fitting.isolated_target_weight",
    )
    if isolated_target_weight <= 0.0 or isolated_target_weight > 1.0:
        raise ProfileError(
            f"{path}: robust_fitting.isolated_target_weight must be in (0, 1]"
        )
    try:
        max_downweighted_run = int(value.get("max_downweighted_run", 2))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProfileError(
            f"{path}: robust_fitting.max_downweighted_run must be a non-negative integer"
        ) from exc
    if max_downweighted_run < 0:
        raise ProfileError(
            f"{path}: robust_fitting.max_downweighted_run must be a non-negative integer"
        )
    temporal_gap_factor = _finite_float(
        value.get("temporal_gap_factor", 2.0),
        path,
        "robust_fitting.temporal_gap_factor",
    )
    if temporal_gap_factor <= 1.0:
        raise ProfileError(
            f"{path}: robust_fitting.temporal_gap_factor must be greater than one"
        )
    moved_fields = sorted(
        set(value)
        & {
            "side_swap_detection",
            "camera_horizontal_axis",
            "side_profile_max_shoulder_projection_ratio",
            "side_profile_bbox_width_ratio",
            "side_swap_vposer_energy_margin",
        }
    )
    if moved_fields:
        raise ProfileError(
            f"{path}: robust_fitting fields {moved_fields} moved to pose_analysis"
        )
    return RobustFitting(
        isolated_target_weight=isolated_target_weight,
        max_downweighted_run=max_downweighted_run,
        temporal_gap_factor=temporal_gap_factor,
    )


def parse_pose_analysis(raw: dict[str, Any], path: Path) -> PoseAnalysis:
    """Parse the required cross-pipeline pose quality-analysis policy."""

    value = raw.get("pose_analysis")
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: pose_analysis must be a mapping")
    enabled = value.get("enabled")
    if not isinstance(enabled, bool):
        raise ProfileError(f"{path}: pose_analysis.enabled must be a boolean")
    side_swap_detection = value.get("side_swap_detection")
    if not isinstance(side_swap_detection, bool):
        raise ProfileError(
            f"{path}: pose_analysis.side_swap_detection must be a boolean"
        )
    if side_swap_detection and not enabled:
        raise ProfileError(
            f"{path}: pose_analysis.side_swap_detection requires enabled: true"
        )
    try:
        camera_horizontal_axis = int(value.get("camera_horizontal_axis", 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProfileError(
            f"{path}: pose_analysis.camera_horizontal_axis must be 0, 1, or 2"
        ) from exc
    if camera_horizontal_axis not in {0, 1, 2}:
        raise ProfileError(
            f"{path}: pose_analysis.camera_horizontal_axis must be 0, 1, or 2"
        )
    side_profile_max_shoulder_projection_ratio = _finite_float(
        value.get("side_profile_max_shoulder_projection_ratio", 0.5),
        path,
        "pose_analysis.side_profile_max_shoulder_projection_ratio",
    )
    if not 0.0 < side_profile_max_shoulder_projection_ratio <= 1.0:
        raise ProfileError(
            f"{path}: pose_analysis.side_profile_max_shoulder_projection_ratio "
            "must be in (0, 1]"
        )
    side_profile_bbox_width_ratio = _finite_float(
        value.get("side_profile_bbox_width_ratio", 1.0),
        path,
        "pose_analysis.side_profile_bbox_width_ratio",
    )
    if side_profile_bbox_width_ratio <= 0.0:
        raise ProfileError(
            f"{path}: pose_analysis.side_profile_bbox_width_ratio must be positive"
        )
    side_swap_vposer_energy_margin = _finite_float(
        value.get("side_swap_vposer_energy_margin", 3.0),
        path,
        "pose_analysis.side_swap_vposer_energy_margin",
    )
    if side_swap_vposer_energy_margin < 0.0:
        raise ProfileError(
            f"{path}: pose_analysis.side_swap_vposer_energy_margin must be non-negative"
        )
    return PoseAnalysis(
        enabled=enabled,
        side_swap_detection=side_swap_detection,
        camera_horizontal_axis=camera_horizontal_axis,
        side_profile_max_shoulder_projection_ratio=(
            side_profile_max_shoulder_projection_ratio
        ),
        side_profile_bbox_width_ratio=side_profile_bbox_width_ratio,
        side_swap_vposer_energy_margin=side_swap_vposer_energy_margin,
    )


def _parse_fixed_smpl_joints(raw: dict[str, Any], path: Path) -> tuple[int, ...]:
    value = raw.get("fixed_smpl_joints", [])
    if not isinstance(value, list):
        raise ProfileError(f"{path}: fixed_smpl_joints must be a list")
    if any(not isinstance(name, str) for name in value):
        raise ProfileError(f"{path}: fixed_smpl_joints entries must be SMPL joint names")

    names = [str(name) for name in value]
    _validate_unique(names, path, "fixed_smpl_joints")
    if any(name.lower() == "root" for name in names):
        raise ProfileError(f"{path}: fixed_smpl_joints must not include the pelvis/root joint")

    # Resolve aliases now so duplicate semantic joints cannot enter under two
    # spellings and later receive conflicting constraints.
    indices = tuple(_smpl_joint_index(name) for name in names)
    if len(indices) != len(set(indices)):
        raise ProfileError(f"{path}: fixed_smpl_joints contains duplicate joint aliases")
    if 0 in indices:
        raise ProfileError(f"{path}: fixed_smpl_joints must not include the pelvis/root joint")
    return indices


def _validate_bounds(bounds: tuple[float, ...], path: Path, field: str) -> None:
    if len(bounds) != 2:
        raise ProfileError(f"{path}: {field} must have [lower, upper]")
    lower, upper = bounds
    if not np.isfinite(lower) or not np.isfinite(upper) or lower <= 0.0 or upper <= lower:
        raise ProfileError(f"{path}: {field} must satisfy 0 < lower < upper")


def _parse_vector_alignments(
    raw: dict[str, Any],
    target_names: set[str],
    path: Path,
) -> tuple[VectorAlignment, ...]:
    value = raw.get("vector_alignments", [])
    if not isinstance(value, list):
        raise ProfileError(f"{path}: vector_alignments must be a list")
    alignments = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ProfileError(f"{path}: vector_alignments[{index}] must be a mapping")
        name = _required_str(item, "name", path, f"vector_alignments[{index}]")
        start = _required_str(item, "start", path, f"vector_alignments[{index}]")
        end = _required_str(item, "end", path, f"vector_alignments[{index}]")
        for field_name, target_name in [("start", start), ("end", end)]:
            if target_name not in target_names:
                raise ProfileError(
                    f"{path}: vector_alignments[{index}].{field_name} references unknown target {target_name!r}"
                )
        weight = _finite_float(item.get("weight", 1.0), path, f"vector_alignments[{index}].weight")
        if weight <= 0.0:
            raise ProfileError(f"{path}: vector_alignments[{index}].weight must be positive")
        alignments.append(VectorAlignment(name=name, start=start, end=end, weight=weight))
    _validate_unique([item.name for item in alignments], path, "vector_alignments.name")
    return tuple(alignments)


def _parse_neutral_angle_term(
    item: Any,
    target_names: set[str],
    path: Path,
    index: int,
) -> NeutralAngleTerm:
    if not isinstance(item, dict):
        raise ProfileError(f"{path}: shape_frame_selection.angle_terms[{index}] must be a mapping")
    name = _required_str(item, "name", path, f"shape_frame_selection.angle_terms[{index}]")
    joints = tuple(_required_list(item, "joints", path, f"shape_frame_selection.angle_terms[{index}]"))  # type: ignore[arg-type]
    if len(joints) != 3:
        raise ProfileError(f"{path}: shape_frame_selection.angle_terms[{index}].joints must have three target names")
    for joint in joints:
        if joint not in target_names:
            raise ProfileError(
                f"{path}: shape_frame_selection.angle_terms[{index}].joints references unknown target {joint!r}"
            )
    degrees = _finite_float(
        item.get("degrees", 180.0),
        path,
        f"shape_frame_selection.angle_terms[{index}].degrees",
    )
    if degrees < 0.0 or degrees > 180.0:
        raise ProfileError(f"{path}: shape_frame_selection.angle_terms[{index}].degrees must be in [0, 180]")
    weight = _finite_float(
        item.get("weight", 1.0),
        path,
        f"shape_frame_selection.angle_terms[{index}].weight",
    )
    if weight <= 0.0:
        raise ProfileError(f"{path}: shape_frame_selection.angle_terms[{index}].weight must be positive")
    return NeutralAngleTerm(name=name, joints=(str(joints[0]), str(joints[1]), str(joints[2])), degrees=degrees, weight=weight)


def _parse_target(item: Any, joint_set: set[str], path: Path, index: int) -> SkeletonTarget:
    if not isinstance(item, dict):
        raise ProfileError(f"{path}: targets[{index}] must be a mapping")
    name = _required_str(item, "name", path, f"targets[{index}]")
    # Every semantic target has parallel source and SMPL constructions, enabling
    # the fitter to compare like with like even when no direct joint exists.
    source = _parse_source_op(_required_mapping(item, "source", path, f"targets[{index}]"), joint_set, path, name)
    smpl = _parse_smpl_op(_required_mapping(item, "smpl", path, f"targets[{index}]"), path, name)
    return SkeletonTarget(name=name, source=source, smpl=smpl)


def _parse_op_parameters(
    raw: dict[str, Any],
    kind: str,
    path: Path,
    field: str,
) -> tuple[float | None, float | None]:
    if kind == "lerp":
        value = raw.get("t")
        return (None if value is None else _finite_float(value, path, f"{field}.t")), None
    if kind == "extrapolate":
        value = raw.get("scale")
        return None, (None if value is None else _finite_float(value, path, f"{field}.scale"))
    return None, None


def _parse_source_op(raw: dict[str, Any], joint_set: set[str], path: Path, target_name: str) -> SourceOp:
    kind = _required_str(raw, "kind", path, f"target {target_name}.source")
    if kind == "joint":
        joint = _required_str(raw, "joint", path, f"target {target_name}.source")
        _require_joint(joint, joint_set, path, f"target {target_name}.source.joint")
        return SourceOp(kind=kind, joint=joint)
    if kind in {"midpoint", "lerp", "extrapolate"}:
        joints = tuple(str(value) for value in _required_list(raw, "joints", path, f"target {target_name}.source"))
        if len(joints) != 2:
            raise ProfileError(f"{path}: target {target_name}.source.{kind} requires exactly two joints")
        for joint in joints:
            _require_joint(joint, joint_set, path, f"target {target_name}.source.joints")
        t, scale = _parse_op_parameters(raw, kind, path, f"target {target_name}.source")
        return SourceOp(kind=kind, joints=joints, t=t, scale=scale)
    raise ProfileError(f"{path}: unsupported source target kind {kind!r} for {target_name}")


def _parse_smpl_op(raw: dict[str, Any], path: Path, target_name: str) -> SmplOp:
    kind = _required_str(raw, "kind", path, f"target {target_name}.smpl")
    if kind == "joint":
        joint = _required_str(raw, "joint", path, f"target {target_name}.smpl")
        _smpl_joint_index(joint)
        return SmplOp(kind=kind, joint=joint)
    if kind == "hip_midpoint":
        return SmplOp(kind=kind, joints=("left_hip", "right_hip"))
    if kind in {"midpoint", "lerp", "extrapolate"}:
        joints = tuple(str(value) for value in _required_list(raw, "joints", path, f"target {target_name}.smpl"))
        if len(joints) != 2:
            raise ProfileError(f"{path}: target {target_name}.smpl.{kind} requires exactly two joints")
        for joint in joints:
            _smpl_joint_index(joint)
        t, scale = _parse_op_parameters(raw, kind, path, f"target {target_name}.smpl")
        return SmplOp(kind=kind, joints=joints, t=t, scale=scale)
    if kind == "mesh_vertex":
        if "vertex" not in raw:
            raise ProfileError(f"{path}: target {target_name}.smpl.mesh_vertex requires vertex")
        vertex = int(raw["vertex"])
        if vertex < 0:
            raise ProfileError(f"{path}: target {target_name}.smpl.mesh_vertex vertex must be non-negative")
        return SmplOp(kind=kind, vertex=vertex)
    raise ProfileError(f"{path}: unsupported SMPL target kind {kind!r} for {target_name}")


def _eval_source_op(profile: SkeletonProfile, source: NDArray[np.float64], op: SourceOp) -> NDArray[np.float64]:
    idx = profile.joint_index
    if op.kind == "joint":
        return source[..., idx[op.joint], :]
    first = source[..., idx[op.joints[0]], :]
    second = source[..., idx[op.joints[1]], :]
    if op.kind == "midpoint":
        return 0.5 * (first + second)
    if op.kind == "lerp":
        t = 0.5 if op.t is None else float(op.t)
        return (1.0 - t) * first + t * second
    if op.kind == "extrapolate":
        # Extrapolation estimates an endpoint beyond the second joint along the
        # first-to-second segment, useful for sparse hand/head end effectors.
        scale = 1.0 if op.scale is None else float(op.scale)
        return second + scale * (second - first)
    raise ValueError(f"unsupported source op kind {op.kind!r}")


def _eval_smpl_op_torch(smpl_joints, op: SmplOp):
    first = smpl_joints[:, _smpl_joint_index(op.joints[0])]
    second = smpl_joints[:, _smpl_joint_index(op.joints[1])]
    if op.kind in {"midpoint", "hip_midpoint"}:
        return 0.5 * (first + second)
    if op.kind == "lerp":
        t = 0.5 if op.t is None else float(op.t)
        return (1.0 - t) * first + t * second
    if op.kind == "extrapolate":
        scale = 1.0 if op.scale is None else float(op.scale)
        return second + scale * (second - first)
    raise ValueError(f"unsupported SMPL op kind {op.kind!r}")


def _eval_smpl_op_numpy(smpl_joints: NDArray[np.float64], op: SmplOp) -> NDArray[np.float64]:
    first = smpl_joints[..., _smpl_joint_index(op.joints[0]), :]
    second = smpl_joints[..., _smpl_joint_index(op.joints[1]), :]
    if op.kind in {"midpoint", "hip_midpoint"}:
        return 0.5 * (first + second)
    if op.kind == "lerp":
        t = 0.5 if op.t is None else float(op.t)
        return (1.0 - t) * first + t * second
    if op.kind == "extrapolate":
        scale = 1.0 if op.scale is None else float(op.scale)
        return second + scale * (second - first)
    raise ValueError(f"unsupported SMPL op kind {op.kind!r}")


def _parse_edges(
    raw: dict[str, Any],
    key: str,
    joint_set: set[str],
    path: Path,
    *,
    validate_joints: bool = True,
) -> tuple[tuple[str, str, str], ...]:
    edges = []
    for item in _required_list(raw, key, path):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ProfileError(f"{path}: {key} entries must be [name, start, end]")
        name, start, end = (str(item[0]), str(item[1]), str(item[2]))
        if validate_joints:
            _require_joint(start, joint_set, path, f"{key}.{name}.start")
            _require_joint(end, joint_set, path, f"{key}.{name}.end")
        edges.append((name, start, end))
    _validate_unique([edge[0] for edge in edges], path, key)
    return tuple(edges)


def _parse_pairs(raw: dict[str, Any], key: str, path: Path) -> tuple[tuple[str, str], ...]:
    pairs = []
    for item in _required_list(raw, key, path):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ProfileError(f"{path}: {key} entries must be [left, right]")
        pairs.append((str(item[0]), str(item[1])))
    return tuple(pairs)


def _parse_joint_names(raw: dict[str, Any], path: Path) -> tuple[str, ...]:
    value = raw.get("joint_names")
    # Accept concise ordered lists and explicit numbered mappings used by some
    # published skeleton specifications.
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: joint_names must be a list or a numbered mapping")
    indexed = {}
    for key, item in value.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise ProfileError(f"{path}: joint_names key {key!r} must be an integer index") from exc
        if index < 0:
            raise ProfileError(f"{path}: joint_names index {index} must be non-negative")
        indexed[index] = str(item)
    # Gaps would make array-index interpretation ambiguous, so numbered mappings
    # must cover exactly 0..J-1.
    expected = list(range(len(indexed)))
    actual = sorted(indexed)
    if actual != expected:
        raise ProfileError(f"{path}: joint_names indices must be contiguous from 0, got {actual}")
    return tuple(indexed[index] for index in expected)


def _validate_root(root: RootInitialization, target_names: set[str], path: Path) -> None:
    for name in [root.pelvis, *root.up]:
        if name not in target_names:
            raise ProfileError(f"{path}: root_initialization target {name!r} is not in targets")
    for pair in root.left_pairs:
        if len(pair) != 2:
            raise ProfileError(f"{path}: root_initialization.left_pairs entries must have two target names")
        for name in pair:
            if name not in target_names:
                raise ProfileError(f"{path}: root_initialization target {name!r} is not in targets")


def _required_mapping(raw: dict[str, Any], key: str, path: Path, parent: str | None = None) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        prefix = f"{parent}." if parent else ""
        raise ProfileError(f"{path}: {prefix}{key} must be a mapping")
    return value


def _required_list(raw: dict[str, Any], key: str, path: Path, parent: str | None = None) -> list[Any]:
    value = raw.get(key)
    if not isinstance(value, list):
        prefix = f"{parent}." if parent else ""
        raise ProfileError(f"{path}: {prefix}{key} must be a list")
    return value


def _required_str(raw: dict[str, Any], key: str, path: Path, parent: str | None = None) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        prefix = f"{parent}." if parent else ""
        raise ProfileError(f"{path}: {prefix}{key} must be a string")
    return value


def _finite_float(value: Any, path: Path, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProfileError(f"{path}: {field} must be a finite number") from exc
    if not np.isfinite(parsed):
        raise ProfileError(f"{path}: {field} must be a finite number")
    return parsed


def _validate_unique(values: list[str] | tuple[str, ...], path: Path, field: str) -> None:
    seen = set()
    duplicate = sorted({value for value in values if value in seen or seen.add(value)})
    if duplicate:
        raise ProfileError(f"{path}: {field} contains duplicate values {duplicate}")


def _require_joint(name: str, joint_set: set[str], path: Path, field: str) -> None:
    if name not in joint_set:
        raise ProfileError(f"{path}: {field} references unknown source joint {name!r}")


def _smpl_joint_index(name: str | None) -> int:
    if name is None or name not in SMPL_JOINT_INDEX:
        raise ProfileError(f"unknown SMPL joint {name!r}")
    return SMPL_JOINT_INDEX[name]


def _normalize_np(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        raise ValueError("cannot normalize a near-zero vector")
    return vector / norm
