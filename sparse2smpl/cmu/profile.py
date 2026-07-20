# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Reviewed YAML mapping used by the CMU direct retargeter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import yaml

from ..profiles import (
    CoordinateTransform,
    PoseAnalysis,
    VisualizationReferenceCamera,
    parse_pose_analysis,
    parse_visualization_reference_camera,
)


# The ordering is the canonical 24-joint base-SMPL order used by 72-value pose
# arrays throughout the package.
SMPL_JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
)
SMPL_JOINT_INDEX = {name: index for index, name in enumerate(SMPL_JOINT_NAMES)}


@dataclass(frozen=True)
class JointMapping:
    """Weighted ASF rotation chain mapped to one base-SMPL joint."""

    smpl_joint: str
    source_joints: tuple[str, ...]
    weights: tuple[float, ...]
    rest_child: str | None


@dataclass(frozen=True)
class ShapeLimb:
    """ASF bone chain corresponding to one measurable SMPL rest limb."""

    name: str
    smpl_start: str
    smpl_end: str
    source_bones: tuple[str, ...]


@dataclass(frozen=True)
class LateralMotionScale:
    """Rule preserving reviewed bilateral motion across skeleton proportions."""

    name: str
    axis: str
    source_anchors: tuple[str, str]
    smpl_anchors: tuple[str, str]
    smpl_joints: tuple[str, ...]
    mode: str


@dataclass(frozen=True)
class MarkerShapeRefinement:
    """Optional C3D-to-SMPL surface refinement selected by the profile."""

    enabled: bool
    coordinate_transform: CoordinateTransform
    source_to_smpl: NDArray[np.float64]
    layout_provider: str | None
    layout_path: Path | None
    marker_vertices: tuple[tuple[str, int], ...]
    missing_layout: str
    max_frames: int
    iterations: int
    min_markers: int
    marker_weight: float
    asf_weight: float
    beta_anchor_weight: float
    translation_l2: float


@dataclass(frozen=True)
class CMUProfile:
    """Validated configuration for CMU ASF/AMC shape fitting and retargeting."""

    name: str
    source_dataset: str
    source_pipeline: str
    skeleton_format: str
    motion_format: str
    sync_metadata_format: str
    pose_analysis: PoseAnalysis
    visualization_reference_camera: VisualizationReferenceCamera | None
    coordinate_transform: CoordinateTransform
    marker_shape_refinement: MarkerShapeRefinement
    length_scale: str | float
    frame_rate: float
    source_to_smpl: NDArray[np.float64]
    joint_mappings: tuple[JointMapping, ...]
    fixed_smpl_joints: tuple[str, ...]
    lateral_motion_scales: tuple[LateralMotionScale, ...]
    shape_limbs: tuple[ShapeLimb, ...]

    @property
    def mapping_by_smpl(self) -> dict[str, JointMapping]:
        """Return joint mappings keyed by canonical base-SMPL joint name."""

        return {mapping.smpl_joint: mapping for mapping in self.joint_mappings}

    @property
    def model_to_source(self) -> NDArray[np.float64]:
        """Return the profile-derived rotation from SMPL model to source axes."""

        return self.source_to_smpl.T


def load_cmu_profile(path: str | Path) -> CMUProfile:
    """Load a direct-retarget YAML profile (compatibility API name).

    New callers should use :func:`load_source_retarget_profile`; this alias is
    retained for the existing Python API and does not influence CLI dispatch.
    """

    return load_source_retarget_profile(path)


def load_source_retarget_profile(path: str | Path) -> CMUProfile:
    """Load and validate a version-1 profile-selected retargeting pipeline.

    Args:
        path: Profile YAML path.

    Returns:
        An immutable profile with a proper coordinate rotation and validated
        joint, shape, fixed-joint, and lateral-motion rules.
    """

    profile_path = Path(path)
    payload = yaml.safe_load(profile_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"direct-retarget profile {profile_path} must contain a YAML mapping")
    if int(payload.get("version", 0)) != 1:
        raise ValueError(f"direct-retarget profile {profile_path} must declare version: 1")

    source = payload.get("source")
    if not isinstance(source, dict):
        raise ValueError("direct-retarget profile must declare a source mapping")
    source_dataset = _required_nonempty_string(source, "dataset", "source")
    source_pipeline = _required_nonempty_string(source, "pipeline", "source")
    skeleton_format = _required_nonempty_string(source, "skeleton_format", "source")
    motion_format = _required_nonempty_string(source, "motion_format", "source")
    sync_metadata_format = _required_nonempty_string(
        source,
        "sync_metadata_format",
        "source",
    )
    if source_pipeline != "acclaim_asf_amc":
        raise ValueError(
            f"unsupported source.pipeline {source_pipeline!r}; expected 'acclaim_asf_amc'"
        )
    if (skeleton_format, motion_format, sync_metadata_format) != ("asf", "amc", "c3d"):
        raise ValueError(
            "acclaim_asf_amc requires source formats asf/amc/c3d"
        )
    pose_analysis = parse_pose_analysis(payload, profile_path)
    visualization_reference_camera = parse_visualization_reference_camera(
        payload,
        profile_path,
    )
    if pose_analysis.enabled or pose_analysis.side_swap_detection:
        raise ValueError(
            "direct-retarget profiles must disable pose analysis and side-swap detection"
        )
    obsolete = [
        key for key in ("model_world", "result_world", "source_to_smpl") if key in payload
    ]
    obsolete.extend(
        f"source.{key}"
        for key in ("world_up_axis", "world_forward_axis")
        if key in source
    )
    obsolete.sort()
    if obsolete:
        raise ValueError(
            "direct-retarget profile uses obsolete coordinate fields "
            f"{obsolete}; declare coordinate_transform instead"
        )
    coordinate_transform, source_to_smpl = _parse_coordinate_transform(payload)
    marker_shape_refinement = _parse_marker_shape_refinement(payload, profile_path)

    mappings = tuple(_parse_joint_mapping(value) for value in payload.get("joint_mappings", ()))
    target_names = [mapping.smpl_joint for mapping in mappings]
    duplicates = sorted({name for name in target_names if target_names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate SMPL joint mappings: {duplicates}")
    if "pelvis" not in target_names:
        raise ValueError("joint_mappings must include the SMPL pelvis/root")
    # A source joint may drive several SMPL joints, but its distributed weights
    # must conserve a total contribution of one.
    source_uses: dict[str, list[float]] = {}
    for mapping in mappings:
        for source, weight in zip(mapping.source_joints, mapping.weights, strict=True):
            source_uses.setdefault(source, []).append(weight)
    invalid_splits = {
        source: weights
        for source, weights in source_uses.items()
        if len(weights) > 1 and not np.isclose(sum(weights), 1.0, atol=1e-7)
    }
    if invalid_splits:
        raise ValueError(
            "one-source-to-many-SMPL mapping weights must sum to one: "
            f"{invalid_splits}"
        )

    # Weakly observed terminal joints are held at identity during direct
    # retargeting rather than receiving arbitrary rotations.
    fixed_values = payload.get("fixed_smpl_joints", ())
    if isinstance(fixed_values, (str, bytes)) or not isinstance(fixed_values, (list, tuple)):
        raise ValueError("fixed_smpl_joints must be a sequence of base-SMPL joint names")
    fixed_smpl_joints = tuple(str(name) for name in fixed_values)
    unknown_fixed = sorted(set(fixed_smpl_joints) - set(SMPL_JOINT_NAMES))
    if unknown_fixed:
        raise ValueError(f"fixed_smpl_joints contains unknown base-SMPL joints: {unknown_fixed}")
    if len(fixed_smpl_joints) != len(set(fixed_smpl_joints)):
        raise ValueError("fixed_smpl_joints contains duplicate joint names")

    lateral_motion_scales = tuple(
        _parse_lateral_motion_scale(value)
        for value in payload.get("lateral_motion_scales", ())
    )
    scale_names = [scale.name for scale in lateral_motion_scales]
    if len(scale_names) != len(set(scale_names)):
        raise ValueError("lateral_motion_scales names must be unique")
    # Overlapping scale rules would make their order observable and ambiguous.
    scaled_joints = [joint for scale in lateral_motion_scales for joint in scale.smpl_joints]
    if len(scaled_joints) != len(set(scaled_joints)):
        raise ValueError("a SMPL joint cannot appear in more than one lateral_motion_scales rule")

    shape_limbs = tuple(_parse_shape_limb(value) for value in payload.get("shape_limb_edges", ()))
    limb_names = [limb.name for limb in shape_limbs]
    if len(limb_names) != len(set(limb_names)):
        raise ValueError("shape_limb_edges names must be unique")
    if not shape_limbs:
        raise ValueError("shape_limb_edges must not be empty")

    length_scale = payload.get("length_scale", "cmu_inches")
    if not isinstance(length_scale, (str, int, float)):
        raise ValueError("length_scale must be 'cmu_inches' or a metres-per-unit number")
    frame_rate = float(payload.get("frame_rate", 0.0))
    if not np.isfinite(frame_rate) or frame_rate <= 0.0:
        raise ValueError("frame_rate must be positive")
    return CMUProfile(
        name=str(payload.get("name", profile_path.stem)),
        source_dataset=source_dataset,
        source_pipeline=source_pipeline,
        skeleton_format=skeleton_format,
        motion_format=motion_format,
        sync_metadata_format=sync_metadata_format,
        pose_analysis=pose_analysis,
        visualization_reference_camera=visualization_reference_camera,
        coordinate_transform=coordinate_transform,
        marker_shape_refinement=marker_shape_refinement,
        length_scale=length_scale,
        frame_rate=frame_rate,
        source_to_smpl=source_to_smpl,
        joint_mappings=mappings,
        fixed_smpl_joints=fixed_smpl_joints,
        lateral_motion_scales=lateral_motion_scales,
        shape_limbs=shape_limbs,
    )


def resolve_length_scale_to_m(profile: CMUProfile, asf_length_unit: float) -> float:
    """Resolve the profile's physical-unit rule after parsing ASF units."""
    if isinstance(profile.length_scale, str):
        if profile.length_scale != "cmu_inches":
            raise ValueError(f"unsupported CMU length_scale mode {profile.length_scale!r}")
        if not np.isfinite(asf_length_unit) or asf_length_unit <= 0.0:
            raise ValueError("ASF :units length must be positive for cmu_inches conversion")
        # CMU states values were multiplied by the ASF 0.45 scale before storage;
        # undo it, then convert the underlying inches to metres.
        return 0.0254 / float(asf_length_unit)
    scale = float(profile.length_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("numeric length_scale must be positive metres per stored unit")
    return scale


def _required_nonempty_string(mapping: dict, key: str, section: str) -> str:
    """Read one required profile string with a section-qualified error."""

    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{section}.{key} must be a non-empty string")
    return value.strip()


def _parse_coordinate_transform(
    payload: dict,
) -> tuple[CoordinateTransform, NDArray[np.float64]]:
    """Parse the shared source-to-native-SMPL axis permutation schema."""

    transform = payload.get("coordinate_transform")
    if not isinstance(transform, dict):
        raise ValueError("direct-retarget profile must declare a coordinate_transform mapping")
    return _parse_coordinate_transform_mapping(transform, "coordinate_transform")


def _parse_coordinate_transform_mapping(
    transform: dict,
    section: str,
) -> tuple[CoordinateTransform, NDArray[np.float64]]:
    """Parse one proper axis-permutation rotation from a profile mapping."""

    raw_axes = transform.get("axes")
    raw_signs = transform.get("signs")
    if not isinstance(raw_axes, (list, tuple)) or not isinstance(raw_signs, (list, tuple)):
        raise ValueError(f"{section}.axes and signs must be sequences")
    try:
        axes = tuple(int(value) for value in raw_axes)
        signs = tuple(float(value) for value in raw_signs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{section} axes and signs must be numeric") from exc
    if len(axes) != 3 or sorted(axes) != [0, 1, 2]:
        raise ValueError(f"{section}.axes must be a 3D permutation")
    if len(signs) != 3 or any(
        not np.isfinite(sign) or sign not in {-1.0, 1.0} for sign in signs
    ):
        raise ValueError(
            f"{section}.signs must be three finite values, each +1 or -1"
        )
    matrix = np.zeros((3, 3), dtype=np.float64)
    matrix[np.arange(3), axes] = signs
    determinant = float(np.linalg.det(matrix))
    if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12) or not np.isclose(
        determinant,
        1.0,
        atol=1e-12,
    ):
        raise ValueError(
            f"{section} must be a proper rotation with determinant +1, "
            f"got {determinant:g}"
        )
    return CoordinateTransform(axes=axes, signs=signs), matrix


def _parse_marker_shape_refinement(
    payload: dict,
    profile_path: Path,
) -> MarkerShapeRefinement:
    value = payload.get("marker_shape_refinement", {})
    if not isinstance(value, dict):
        raise ValueError("marker_shape_refinement must be a mapping")
    enabled = bool(value.get("enabled", False))
    transform_value = value.get(
        "coordinate_transform",
        {"axes": [0, 1, 2], "signs": [1, 1, 1]},
    )
    if not isinstance(transform_value, dict):
        raise ValueError(
            "marker_shape_refinement.coordinate_transform must be a mapping"
        )
    coordinate_transform, source_to_smpl = _parse_coordinate_transform_mapping(
        transform_value,
        "marker_shape_refinement.coordinate_transform",
    )
    provider_value = value.get("layout_provider")
    layout_provider = None if provider_value is None else str(provider_value).strip().lower()
    if layout_provider not in {None, "moshpp"}:
        raise ValueError(
            "marker_shape_refinement.layout_provider must be 'moshpp' when provided"
        )
    path_value = value.get("layout_file")
    layout_path = None
    if path_value is not None:
        layout_path = Path(str(path_value))
        if not layout_path.is_absolute():
            layout_path = profile_path.parent / layout_path
    vertices_value = value.get("marker_vertices", {})
    if not isinstance(vertices_value, dict):
        raise ValueError("marker_shape_refinement.marker_vertices must be a mapping")
    marker_vertices: list[tuple[str, int]] = []
    for raw_name, raw_index in vertices_value.items():
        name = str(raw_name).strip()
        try:
            index = int(raw_index)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"marker vertex for {name!r} must be a non-negative integer"
            ) from exc
        if not name or index < 0:
            raise ValueError(
                "marker_shape_refinement marker names must be non-empty and "
                "vertex indices non-negative"
            )
        marker_vertices.append((name, index))
    sources = sum(
        item is not None and item != ()
        for item in (layout_provider, layout_path, tuple(marker_vertices))
    )
    if sources > 1:
        raise ValueError(
            "marker_shape_refinement must use only one of layout_provider, "
            "layout_file, or marker_vertices"
        )
    if enabled and sources == 0:
        raise ValueError(
            "enabled marker_shape_refinement requires a marker attachment layout"
        )
    missing_layout = str(value.get("missing_layout", "error")).strip().lower()
    if missing_layout not in {"error", "skip"}:
        raise ValueError("marker_shape_refinement.missing_layout must be error or skip")

    def positive_int(key: str, default: int) -> int:
        try:
            parsed = int(value.get(key, default))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"marker_shape_refinement.{key} must be positive") from exc
        if parsed <= 0:
            raise ValueError(f"marker_shape_refinement.{key} must be positive")
        return parsed

    def nonnegative_float(key: str, default: float, *, positive: bool = False) -> float:
        try:
            parsed = float(value.get(key, default))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"marker_shape_refinement.{key} must be finite and non-negative"
            ) from exc
        if not np.isfinite(parsed) or parsed < 0.0 or (positive and parsed == 0.0):
            qualification = "positive" if positive else "non-negative"
            raise ValueError(
                f"marker_shape_refinement.{key} must be finite and {qualification}"
            )
        return parsed

    return MarkerShapeRefinement(
        enabled=enabled,
        coordinate_transform=coordinate_transform,
        source_to_smpl=source_to_smpl,
        layout_provider=layout_provider,
        layout_path=layout_path,
        marker_vertices=tuple(marker_vertices),
        missing_layout=missing_layout,
        max_frames=positive_int("max_frames", 24),
        iterations=positive_int("iterations", 100),
        min_markers=positive_int("min_markers", 12),
        marker_weight=nonnegative_float("marker_weight", 1.0, positive=True),
        asf_weight=nonnegative_float("asf_weight", 1.0, positive=True),
        beta_anchor_weight=nonnegative_float("beta_anchor_weight", 0.1),
        translation_l2=nonnegative_float("translation_l2", 10.0),
    )


def _parse_joint_mapping(value) -> JointMapping:
    if not isinstance(value, dict):
        raise ValueError("each joint_mappings entry must be a mapping")
    target = str(value.get("smpl", ""))
    if target not in SMPL_JOINT_INDEX:
        raise ValueError(f"unknown base-SMPL joint {target!r}")
    sources = tuple(str(name) for name in value.get("sources", ()))
    if not sources:
        raise ValueError(f"mapping for {target} must contain at least one source joint")
    # Omitted weights mean full contribution from each listed source; explicit
    # weights are mainly used when one source rotation is split across joints.
    weights_value = value.get("weights")
    weights = tuple(float(weight) for weight in weights_value) if weights_value is not None else (1.0,) * len(sources)
    if len(weights) != len(sources):
        raise ValueError(f"mapping for {target} has inconsistent sources and weights")
    if any(not np.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError(f"mapping weights for {target} must be finite and non-negative")
    rest_child_value = value.get("rest_child")
    rest_child = None if rest_child_value is None else str(rest_child_value)
    if rest_child is not None and rest_child not in SMPL_JOINT_INDEX:
        raise ValueError(f"mapping for {target} has unknown rest_child {rest_child!r}")
    if rest_child == target:
        raise ValueError(f"mapping for {target} cannot use itself as rest_child")
    return JointMapping(target, sources, weights, rest_child)


def _parse_shape_limb(value) -> ShapeLimb:
    if not isinstance(value, dict):
        raise ValueError("each shape_limb_edges entry must be a mapping")
    smpl = tuple(str(name) for name in value.get("smpl", ()))
    sources = tuple(str(name) for name in value.get("source_bones", ()))
    if len(smpl) != 2 or any(name not in SMPL_JOINT_INDEX for name in smpl):
        raise ValueError("shape limb smpl must contain two known SMPL joint names")
    if not sources:
        raise ValueError("shape limb source_bones must not be empty")
    return ShapeLimb(str(value.get("name", "")), smpl[0], smpl[1], sources)


def _parse_lateral_motion_scale(value) -> LateralMotionScale:
    if not isinstance(value, dict):
        raise ValueError("each lateral_motion_scales entry must be a mapping")
    name = str(value.get("name", ""))
    if not name:
        raise ValueError("each lateral_motion_scales entry must have a name")
    axis = str(value.get("axis", "x")).lower()
    if axis not in {"x", "y", "z"}:
        raise ValueError(f"lateral motion scale {name!r} has invalid axis {axis!r}")
    mode = str(value.get("mode", "hip_width_ratio")).lower()
    valid_modes = {"hip_width_ratio", "preserve_bilateral_spans"}
    if mode not in valid_modes:
        raise ValueError(
            f"lateral motion scale {name!r} has invalid mode {mode!r}; "
            f"expected one of {sorted(valid_modes)}"
        )
    source_anchors = tuple(str(item) for item in value.get("source_anchors", ()))
    smpl_anchors = tuple(str(item) for item in value.get("smpl_anchors", ()))
    smpl_joints = tuple(str(item) for item in value.get("smpl_joints", ()))
    if len(source_anchors) != 2:
        raise ValueError(f"lateral motion scale {name!r} needs two source_anchors")
    if len(smpl_anchors) != 2 or any(item not in SMPL_JOINT_INDEX for item in smpl_anchors):
        raise ValueError(f"lateral motion scale {name!r} needs two known smpl_anchors")
    if not smpl_joints or any(item not in SMPL_JOINT_INDEX for item in smpl_joints):
        raise ValueError(f"lateral motion scale {name!r} needs known smpl_joints")
    if len(smpl_joints) != len(set(smpl_joints)):
        raise ValueError(f"lateral motion scale {name!r} contains duplicate smpl_joints")
    # Span preservation consumes adjacent left/right pairs, so validate the
    # ordering here rather than relying on retargeter indexing.
    if mode == "preserve_bilateral_spans":
        if len(smpl_joints) % 2:
            raise ValueError(
                f"lateral motion scale {name!r} must list left/right SMPL joint pairs"
            )
        for left, right in zip(smpl_joints[::2], smpl_joints[1::2], strict=True):
            if not left.startswith("left_") or right != f"right_{left[5:]}":
                raise ValueError(
                    f"lateral motion scale {name!r} must list each left joint "
                    "immediately before its matching right joint"
                )
    return LateralMotionScale(
        name,
        axis,
        source_anchors,
        smpl_anchors,
        smpl_joints,
        mode,
    )
