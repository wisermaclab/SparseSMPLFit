# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Direct ASF/AMC rotation retargeting to base SMPL.

Conventions
-----------
Rotations are active, right-handed 3x3 matrices acting on column vectors. ASF's
declared fixed-axis order is evaluated left-to-right (and therefore pre-multiplied
in this matrix convention).
For a source bone, the local motion in the ASF rest/world basis is
``C @ M @ C.T``.  Acclaim's reference formula is written for row vectors as
``Cinv @ M @ C``; transposing that formula into this module's column-vector
convention reverses the conjugation. Source global frames are then transferred
through source/SMPL rest-bone alignments before SMPL-local rotations are
recovered from the SMPL hierarchy. Optional profile rules preserve bilateral
lateral motion when the shaped target is narrower than the source skeleton.
No IK, pose optimizer, marker fitter, or VPoser decoder participates in this
direct path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..models import load_smpl_model
from ..progress import ProgressCallback
from .profile import CMUProfile, LateralMotionScale, SMPL_JOINT_INDEX, SMPL_JOINT_NAMES
from .rotations import (
    axis_angle_to_matrix,
    compose_euler,
    matrix_to_axis_angle,
    unwrap_axis_angle_sequence,
    validate_rotation_matrices,
)
from .types import AMCMotion, ASFSkeleton


@dataclass(frozen=True)
class RetargetedSMPL:
    """Direct-retargeting result in native-model local matrices and poses."""

    local_rotations: NDArray[np.float64]
    poses: NDArray[np.float64]
    trans: NDArray[np.float64]
    root_joint_offset: NDArray[np.float64]
    frame_ids: NDArray[np.int64]
    metrics: dict[str, float]


def retarget_to_smpl(
    skeleton: ASFSkeleton,
    motion: AMCMotion,
    profile: CMUProfile,
    *,
    betas: NDArray[np.float64],
    gender: str,
    model_root: str | Path = "models/smpl_models",
    device: str = "cpu",
    progress: ProgressCallback | None = None,
) -> RetargetedSMPL:
    """Directly transfer parsed local AMC rotations and align root translation."""
    beta_values = np.asarray(betas, dtype=np.float64).reshape(-1)
    if beta_values.shape != (10,) or not np.all(np.isfinite(beta_values)):
        raise ValueError("base-SMPL conversion requires ten finite betas")
    _validate_profile_sources(skeleton, profile)

    # Compute source motion, shaped target rest geometry, and alignment in
    # separate stages so each coordinate convention has a clear boundary.
    progress_label = "motion retarget"
    if progress is not None:
        progress(progress_label, 0, 5, "source rotations")
    transform = profile.source_to_smpl
    source_rotations = _source_local_rotations(skeleton, motion)
    if progress is not None:
        progress(progress_label, 1, 5, "source hierarchy")
    source_globals = _source_global_rotations(skeleton, source_rotations)
    if progress is not None:
        progress(progress_label, 2, 5, "SMPL rest shape")
    rest_joints, smpl_parents = _smpl_rest_skeleton(
        beta_values,
        gender=gender,
        model_root=model_root,
        device=device,
    )
    if progress is not None:
        progress(progress_label, 3, 5, "joint alignment")
    local, alignment_metrics = _rest_aligned_smpl_rotations(
        skeleton,
        profile,
        source_rotations,
        source_globals,
        rest_joints,
        smpl_parents,
    )
    validate_rotation_matrices(local)
    if progress is not None:
        progress(progress_label, 4, 5, "serializing rotations")

    frame_count = motion.frame_count
    # Matrix rotations are authoritative during retargeting; axis-angle branch
    # unwrapping is postponed until serialization to avoid discontinuity artifacts.
    pose_vectors = unwrap_axis_angle_sequence(matrix_to_axis_angle(local))
    poses = pose_vectors.reshape(frame_count, 72)
    root_positions = _root_positions(skeleton, motion, transform)
    # smplx applies global_orient about the shaped rest pelvis. Its output
    # pelvis is therefore rest_joints[0] + transl, independent of root
    # rotation. Align that evaluated pelvis exactly with the converted AMC
    # root position.
    trans = root_positions - rest_joints[0]
    # Metrics expose numerical validity and root-motion scale without requiring a
    # caller to load proprietary SMPL geometry again.
    root_steps = np.linalg.norm(np.diff(root_positions, axis=0), axis=1)
    displacement = np.linalg.norm(root_positions[-1] - root_positions[0]) if frame_count > 1 else 0.0
    orthogonality = np.swapaxes(local, -1, -2) @ local - np.eye(3)
    metrics = {
        "frames": float(frame_count),
        "mapped_smpl_joints": float(len(profile.joint_mappings)),
        "unmapped_smpl_joints": float(len(SMPL_JOINT_NAMES) - len(profile.joint_mappings)),
        "max_rotation_orthogonality_error": float(np.max(np.abs(orthogonality))),
        "min_rotation_determinant": float(np.min(np.linalg.det(local))),
        "root_displacement_metres": float(displacement),
        "root_path_length_metres": float(np.sum(root_steps)),
        "max_root_translation_step_metres": float(np.max(root_steps)) if len(root_steps) else 0.0,
        **alignment_metrics,
    }
    if progress is not None:
        progress(progress_label, 5, 5, "complete")
    return RetargetedSMPL(
        local_rotations=local.astype(np.float64),
        poses=poses.astype(np.float64),
        trans=trans.astype(np.float64),
        root_joint_offset=rest_joints[0].astype(np.float64),
        frame_ids=motion.frame_ids.copy(),
        metrics=metrics,
    )


def _source_local_rotations(
    skeleton: ASFSkeleton, motion: AMCMotion
) -> dict[str, NDArray[np.float64]]:
    frame_count = motion.frame_count
    source: dict[str, NDArray[np.float64]] = {}
    # Root rows may interleave translation and rotation; select rotation columns
    # by their ASF-declared names rather than fixed positions.
    root_rotation_channels = tuple(channel for channel in skeleton.root.order if channel.startswith("r"))
    root_indices = [skeleton.root.order.index(channel) for channel in root_rotation_channels]
    root_c = compose_euler(skeleton.root.orientation, skeleton.root.axis_order)
    root_matrices = np.empty((frame_count, 3, 3), dtype=np.float64)
    for frame in range(frame_count):
        motion_matrix = compose_euler(motion.channels["root"][frame, root_indices], root_rotation_channels)
        root_matrices[frame] = root_c @ motion_matrix @ root_c.T
    source["root"] = root_matrices

    for bone in skeleton.bones:
        if not bone.dof:
            # A bone with no motion channels remains at identity for all frames,
            # but still participates in global hierarchy accumulation.
            source[bone.name] = np.broadcast_to(np.eye(3), (frame_count, 3, 3)).copy()
            continue
        correction = compose_euler(bone.axis, bone.axis_order)
        matrices = np.empty((frame_count, 3, 3), dtype=np.float64)
        for frame in range(frame_count):
            motion_matrix = compose_euler(motion.channels[bone.name][frame], bone.dof)
            matrices[frame] = correction @ motion_matrix @ correction.T
        source[bone.name] = matrices
    return source


def _source_global_rotations(
    skeleton: ASFSkeleton,
    local_rotations: dict[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    """Accumulate ASF local motion frames through the source hierarchy."""
    global_rotations = {"root": local_rotations["root"]}
    remaining = {bone.name for bone in skeleton.bones}
    # Resolve bones in topological waves so input file order need not match the
    # hierarchy order.
    while remaining:
        ready = [name for name in remaining if skeleton.parents[name] in global_rotations]
        if not ready:
            raise ValueError("ASF hierarchy cannot be traversed from root")
        for name in ready:
            parent = skeleton.parents[name]
            global_rotations[name] = global_rotations[parent] @ local_rotations[name]
            remaining.remove(name)
    return global_rotations


def _rest_aligned_smpl_rotations(
    skeleton: ASFSkeleton,
    profile: CMUProfile,
    source_local: dict[str, NDArray[np.float64]],
    source_global: dict[str, NDArray[np.float64]],
    smpl_rest_joints: NDArray[np.float64],
    smpl_parents: NDArray[np.int64],
) -> tuple[NDArray[np.float64], dict[str, float]]:
    """Transfer source global segment frames, then recover SMPL locals.

    A mapped source bone describes an outgoing segment, while a SMPL pose joint
    rotates the segment from that joint to its child. A static minimum-swing
    pre-rotation maps the target rest direction to the source rest direction,
    so the posed target segment follows the source instead of applying source
    angles to an incompatible rest skeleton.
    """
    frame_count = next(iter(source_global.values())).shape[0]
    joint_count = len(SMPL_JOINT_NAMES)
    if smpl_rest_joints.shape != (joint_count, 3):
        raise ValueError(f"SMPL rest joints must have shape ({joint_count}, 3)")
    parents = np.asarray(smpl_parents, dtype=np.int64).reshape(-1)
    if parents.shape != (joint_count,):
        raise ValueError(f"SMPL parents must have shape ({joint_count},)")
    children = _smpl_children(parents)
    source_to_smpl = profile.source_to_smpl
    model_to_source = profile.model_to_source
    scale_by_joint, scale_metrics = _lateral_scale_parameters(
        skeleton,
        profile,
        smpl_rest_joints,
    )

    desired_globals: dict[int, NDArray[np.float64]] = {}
    aligned_joint_count = 0
    clipped_frame_count = 0
    target_root_global: NDArray[np.float64] | None = None
    for mapping in profile.joint_mappings:
        target_index = SMPL_JOINT_INDEX[mapping.smpl_joint]
        mapped_source_global = _mapped_source_global_rotations(
            skeleton,
            mapping.source_joints,
            mapping.weights,
            source_local,
            source_global,
        )
        # Change each source global rotation into native SMPL model coordinates.
        # Keeping retargeting in this frame lets every source pipeline share the
        # same model geometry and leaves AMASS conversion to serialization.
        converted_global = (
            source_to_smpl[None]
            @ mapped_source_global
            @ model_to_source[None]
        )
        if target_index == 0:
            desired_globals[target_index] = converted_global
            target_root_global = converted_global
            continue

        child_index = _rest_alignment_child(mapping.rest_child, target_index, children, parents)
        if child_index is None:
            desired_globals[target_index] = converted_global
            continue
        source_name = mapping.source_joints[-1]
        if source_name == "root":
            raise ValueError(f"non-root SMPL joint {mapping.smpl_joint!r} cannot align to ASF root")
        source_bone = skeleton.bone_by_name[source_name]
        # Rest alignment maps a canonical SMPL offset into the source bone's
        # canonical ASF direction.  The source motion and world transform are
        # then applied by ``converted_global`` above.
        source_direction = source_bone.direction
        target_offset = smpl_rest_joints[child_index] - smpl_rest_joints[target_index]
        # Static minimum-swing alignment reconciles different source/target rest
        # bone directions before applying time-varying source motion.
        model_direction_in_source = model_to_source @ target_offset
        rest_alignment_in_source = _rotation_between_vectors(
            model_direction_in_source,
            source_direction,
        )
        # Replace the unaligned model-to-source suffix with its rest-aligned
        # equivalent while keeping the source motion in native model space.
        target_global = (
            source_to_smpl[None]
            @ mapped_source_global
            @ rest_alignment_in_source[None]
            @ model_to_source[None]
        )
        aligned_joint_count += 1

        scale_parameters = scale_by_joint.get(target_index)
        if scale_parameters is not None:
            if target_root_global is None:
                raise ValueError("SMPL pelvis mapping must precede lateral motion scale mappings")
            axis_index, width_ratio = scale_parameters
            target_length = float(np.linalg.norm(target_offset))
            # ``source_direction`` is expressed in the profile's source frame,
            # whereas ``converted_global`` accepts a model-frame vector.  Keep
            # this source-vector path explicit so profiles whose source and
            # model frames differ do not accidentally mix coordinate domains.
            source_model_direction = np.einsum(
                "tij,j->ti",
                source_to_smpl[None] @ mapped_source_global,
                source_direction,
            )
            root_local_direction = np.einsum(
                "tij,tj->ti", np.swapaxes(target_root_global, -1, -2), source_model_direction
            )
            requested_component = (
                width_ratio * (source_bone.length / target_length) * root_local_direction[:, axis_index]
            )
            clipped_frame_count += int(np.count_nonzero(np.abs(requested_component) >= 1.0))
            component = np.clip(requested_component, -1.0 + 1e-9, 1.0 - 1e-9)
            perpendicular = root_local_direction.copy()
            perpendicular[:, axis_index] = 0.0
            perpendicular_norm = np.linalg.norm(perpendicular, axis=1)
            if np.any(perpendicular_norm < 1e-10):
                raise ValueError(
                    f"lateral motion scale for {mapping.smpl_joint!r} encountered a direction "
                    "parallel to its protected axis"
                )
            perpendicular /= perpendicular_norm[:, None]
            target_root_direction = perpendicular * np.sqrt(1.0 - component**2)[:, None]
            target_root_direction[:, axis_index] = component
            target_model_direction = np.einsum(
                "tij,tj->ti", target_root_global, target_root_direction
            )
            swing = _rotation_between_vector_batches(
                source_model_direction,
                target_model_direction,
            )
            target_global = swing @ target_global
        desired_globals[target_index] = target_global

    if 0 not in desired_globals:
        raise ValueError("CMU profile does not map the SMPL pelvis/root")
    span_clipped_count, span_metrics = _preserve_bilateral_spans(
        skeleton,
        profile,
        source_global,
        smpl_rest_joints,
        parents,
        desired_globals,
    )
    clipped_frame_count += span_clipped_count
    fixed_indices = {SMPL_JOINT_INDEX[name] for name in profile.fixed_smpl_joints}
    identity = np.broadcast_to(np.eye(3), (frame_count, 3, 3))
    local = np.broadcast_to(np.eye(3), (frame_count, joint_count, 3, 3)).copy()
    actual_globals = np.empty_like(local)
    # Recover local rotations in canonical hierarchy order from the desired
    # globals. Unmapped and fixed joints intentionally remain at rest identity.
    for target_index in range(joint_count):
        parent_index = int(parents[target_index])
        parent_global = identity if parent_index < 0 else actual_globals[:, parent_index]
        if target_index in desired_globals:
            local[:, target_index] = (
                np.swapaxes(parent_global, -1, -2) @ desired_globals[target_index]
            )
        if target_index in fixed_indices:
            local[:, target_index] = identity
        actual_globals[:, target_index] = parent_global @ local[:, target_index]

    metrics = {
        "rest_aligned_smpl_joints": float(aligned_joint_count),
        "fixed_rest_smpl_joints": float(len(fixed_indices)),
        "lateral_scale_clipped_frames": float(clipped_frame_count),
        **scale_metrics,
        **span_metrics,
    }
    return local, metrics


def _mapped_source_global_rotations(
    skeleton: ASFSkeleton,
    source_names: tuple[str, ...],
    weights: tuple[float, ...],
    source_local: dict[str, NDArray[np.float64]],
    source_global: dict[str, NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Return the source global frame represented by one profile mapping."""
    # The common one-to-one mapping can return its source global directly. Split
    # mappings instead compose weighted local rotations along one hierarchy chain.
    if all(np.isclose(weight, 1.0) for weight in weights):
        return source_global[source_names[-1]]
    first = source_names[0]
    parent = "" if first == "root" else skeleton.parents[first]
    frame_count = source_global["root"].shape[0]
    result = (
        np.broadcast_to(np.eye(3), (frame_count, 3, 3)).copy()
        if first == "root"
        else source_global[parent].copy()
    )
    previous = parent
    for source_name, weight in zip(source_names, weights, strict=True):
        if source_name != "root" and skeleton.parents[source_name] != previous:
            raise ValueError("weighted source mappings must form one contiguous ASF hierarchy chain")
        rotation = source_local[source_name]
        if not np.isclose(weight, 1.0):
            rotation = axis_angle_to_matrix(matrix_to_axis_angle(rotation) * float(weight))
        result = result @ rotation
        previous = source_name
    return result


def _smpl_children(parents: NDArray[np.int64]) -> tuple[tuple[int, ...], ...]:
    children: list[list[int]] = [[] for _ in range(len(parents))]
    for child, parent in enumerate(parents):
        if parent >= 0:
            children[int(parent)].append(child)
    return tuple(tuple(values) for values in children)


def _rest_alignment_child(
    declared_child: str | None,
    target_index: int,
    children: tuple[tuple[int, ...], ...],
    parents: NDArray[np.int64],
) -> int | None:
    if declared_child is not None:
        child_index = SMPL_JOINT_INDEX[declared_child]
        if int(parents[child_index]) != target_index:
            target_name = SMPL_JOINT_NAMES[target_index]
            raise ValueError(f"rest_child {declared_child!r} is not a direct child of {target_name!r}")
        return child_index
    target_children = children[target_index]
    if len(target_children) == 1:
        return target_children[0]
    if len(target_children) == 0 or target_index == 0:
        return None
    target_name = SMPL_JOINT_NAMES[target_index]
    raise ValueError(f"mapping for branching SMPL joint {target_name!r} must declare rest_child")


def _rotation_between_vectors(source: NDArray[np.float64], target: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the minimum proper rotation mapping ``source`` onto ``target``."""
    source_value = np.asarray(source, dtype=np.float64).reshape(3)
    target_value = np.asarray(target, dtype=np.float64).reshape(3)
    source_norm = float(np.linalg.norm(source_value))
    target_norm = float(np.linalg.norm(target_value))
    if source_norm < 1e-12 or target_norm < 1e-12:
        raise ValueError("cannot align a zero-length rest or posed direction")
    source_unit = source_value / source_norm
    target_unit = target_value / target_norm
    cross = np.cross(source_unit, target_unit)
    cosine = float(np.clip(np.dot(source_unit, target_unit), -1.0, 1.0))
    sine_squared = float(np.dot(cross, cross))
    if sine_squared < 1e-16:
        if cosine > 0.0:
            return np.eye(3)
        # Antiparallel vectors have infinitely many 180-degree solutions. Choose
        # a stable axis from the least-aligned Cartesian basis.
        basis = np.eye(3)[int(np.argmin(np.abs(source_unit)))]
        axis = np.cross(source_unit, basis)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    x, y, z = cross
    skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + skew + (skew @ skew) * ((1.0 - cosine) / sine_squared)


def _rotation_between_vector_batches(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> NDArray[np.float64]:
    source_values = np.asarray(source, dtype=np.float64)
    target_values = np.asarray(target, dtype=np.float64)
    if source_values.shape != target_values.shape or source_values.ndim != 2 or source_values.shape[1] != 3:
        raise ValueError("batched direction alignment requires matching (T, 3) arrays")
    return np.stack(
        [_rotation_between_vectors(a, b) for a, b in zip(source_values, target_values, strict=True)]
    )


def _preserve_bilateral_spans(
    skeleton: ASFSkeleton,
    profile: CMUProfile,
    source_global: dict[str, NDArray[np.float64]],
    smpl_rest_joints: NDArray[np.float64],
    smpl_parents: NDArray[np.int64],
    desired_globals: dict[int, NDArray[np.float64]],
) -> tuple[int, dict[str, float]]:
    """Preserve source child-joint spans without changing SMPL bone lengths.

    Each configured left/right pair names the SMPL joints that rotate an
    outgoing segment (hips for knees, knees for ankles, and so on).  Source FK
    supplies the corresponding child endpoints.  The source parent midpoint is
    translated onto the current target parent midpoint, after which each
    target segment is swung so its child has the same root-local lateral
    coordinate as that translated source endpoint.  The other two direction
    components and the exact shaped-SMPL segment length are retained.
    """
    span_rules = [
        rule
        for rule in profile.lateral_motion_scales
        if rule.mode == "preserve_bilateral_spans"
    ]
    if not span_rules:
        return 0, {}

    parents = np.asarray(smpl_parents, dtype=np.int64)
    joint_count = len(SMPL_JOINT_NAMES)
    frame_count = source_global["root"].shape[0]
    identity = np.broadcast_to(np.eye(3), (frame_count, 3, 3))
    children = _smpl_children(parents)
    mappings = {
        SMPL_JOINT_INDEX[mapping.smpl_joint]: mapping
        for mapping in profile.joint_mappings
    }
    source_positions = _source_posed_endpoints(skeleton, source_global)
    transform = profile.source_to_smpl
    root_global = desired_globals[0]
    root_inverse = np.swapaxes(root_global, -1, -2)
    fixed_indices = {SMPL_JOINT_INDEX[name] for name in profile.fixed_smpl_joints}

    # Index each pair by its first (left) joint so both sides can be corrected
    # together during one hierarchy traversal.
    pairs_by_first: dict[int, tuple[LateralMotionScale, int, int]] = {}
    metrics: dict[str, float] = {}
    max_error_by_rule = {rule.name: 0.0 for rule in span_rules}
    pair_count_by_rule = {rule.name: 0 for rule in span_rules}
    for rule in span_rules:
        for left_name, right_name in zip(
            rule.smpl_joints[::2],
            rule.smpl_joints[1::2],
            strict=True,
        ):
            left_index = SMPL_JOINT_INDEX[left_name]
            right_index = SMPL_JOINT_INDEX[right_name]
            if left_index >= right_index:
                raise ValueError(
                    f"bilateral span rule {rule.name!r} must follow SMPL hierarchy order"
                )
            pairs_by_first[left_index] = (rule, left_index, right_index)
            pair_count_by_rule[rule.name] += 1

    actual_globals = np.empty((frame_count, joint_count, 3, 3), dtype=np.float64)
    target_positions = np.empty((frame_count, joint_count, 3), dtype=np.float64)
    clipped_count = 0

    def target_position(index: int) -> NDArray[np.float64]:
        parent_index = int(parents[index])
        if parent_index < 0:
            return np.broadcast_to(smpl_rest_joints[index], (frame_count, 3)).copy()
        if parent_index >= index:
            raise ValueError("SMPL hierarchy must place every parent before its child")
        offset = smpl_rest_joints[index] - smpl_rest_joints[parent_index]
        return target_positions[:, parent_index] + np.einsum(
            "tij,j->ti", actual_globals[:, parent_index], offset
        )

    for target_index in range(joint_count):
        target_positions[:, target_index] = target_position(target_index)
        pair = pairs_by_first.get(target_index)
        if pair is not None:
            rule, left_index, right_index = pair
            target_positions[:, right_index] = target_position(right_index)
            axis_index = {"x": 0, "y": 1, "z": 2}[rule.axis]
            corrected_coordinates: list[NDArray[np.float64]] = []
            source_child_coordinates: list[NDArray[np.float64]] = []
            source_parent_coordinates: list[NDArray[np.float64]] = []
            target_parent_coordinates: list[NDArray[np.float64]] = []
            pair_data = []
            for joint_index in (left_index, right_index):
                mapping = mappings.get(joint_index)
                if mapping is None:
                    joint_name = SMPL_JOINT_NAMES[joint_index]
                    raise ValueError(
                        f"bilateral span rule {rule.name!r} references unmapped joint "
                        f"{joint_name!r}"
                    )
                child_index = _rest_alignment_child(
                    mapping.rest_child,
                    joint_index,
                    children,
                    parents,
                )
                if child_index is None:
                    joint_name = SMPL_JOINT_NAMES[joint_index]
                    raise ValueError(
                        f"bilateral span rule {rule.name!r} joint {joint_name!r} "
                        "has no outgoing SMPL segment"
                    )
                source_child = mapping.source_joints[-1]
                if source_child == "root":
                    raise ValueError(
                        f"bilateral span rule {rule.name!r} cannot use the ASF root as a child"
                    )
                source_parent = skeleton.parents[source_child]
                source_child_world = np.einsum(
                    "ij,tj->ti", transform, source_positions[source_child]
                )
                source_parent_world = np.einsum(
                    "ij,tj->ti", transform, source_positions[source_parent]
                )
                source_child_local = np.einsum(
                    "tij,tj->ti", root_inverse, source_child_world
                )
                source_parent_local = np.einsum(
                    "tij,tj->ti", root_inverse, source_parent_world
                )
                target_parent_local = np.einsum(
                    "tij,tj->ti", root_inverse, target_positions[:, joint_index]
                )
                source_child_coordinates.append(source_child_local[:, axis_index])
                source_parent_coordinates.append(source_parent_local[:, axis_index])
                target_parent_coordinates.append(target_parent_local[:, axis_index])
                pair_data.append((joint_index, child_index, target_parent_local))

            # Translate source and target parent midpoints together, then retain
            # each source child's lateral offset from that common center.
            source_parent_center = 0.5 * (
                source_parent_coordinates[0] + source_parent_coordinates[1]
            )
            target_parent_center = 0.5 * (
                target_parent_coordinates[0] + target_parent_coordinates[1]
            )
            desired_coordinates = [
                target_parent_center + source_coordinate - source_parent_center
                for source_coordinate in source_child_coordinates
            ]

            for (joint_index, child_index, target_parent_local), desired_coordinate in zip(
                pair_data,
                desired_coordinates,
                strict=True,
            ):
                target_offset = smpl_rest_joints[child_index] - smpl_rest_joints[joint_index]
                target_length = float(np.linalg.norm(target_offset))
                requested = (
                    desired_coordinate - target_parent_local[:, axis_index]
                ) / target_length
                clipped_count += int(np.count_nonzero(np.abs(requested) >= 1.0))
                # A unit direction cannot realize an axis component outside
                # [-1, 1]; clip while counting affected frames for provenance.
                component = np.clip(requested, -1.0 + 1e-9, 1.0 - 1e-9)
                baseline_world_direction = np.einsum(
                    "tij,j->ti", desired_globals[joint_index], target_offset
                )
                baseline_root_direction = np.einsum(
                    "tij,tj->ti", root_inverse, baseline_world_direction
                ) / target_length
                perpendicular = baseline_root_direction.copy()
                perpendicular[:, axis_index] = 0.0
                perpendicular_norm = np.linalg.norm(perpendicular, axis=1)
                if np.any(perpendicular_norm < 1e-10):
                    joint_name = SMPL_JOINT_NAMES[joint_index]
                    raise ValueError(
                        f"bilateral span rule {rule.name!r} for {joint_name!r} "
                        "encountered a segment parallel to its protected axis"
                    )
                perpendicular /= perpendicular_norm[:, None]
                corrected_root_direction = (
                    perpendicular * np.sqrt(1.0 - component**2)[:, None]
                )
                corrected_root_direction[:, axis_index] = component
                corrected_world_direction = np.einsum(
                    "tij,tj->ti", root_global, corrected_root_direction
                )
                swing = _rotation_between_vector_batches(
                    baseline_world_direction,
                    corrected_world_direction,
                )
                desired_globals[joint_index] = swing @ desired_globals[joint_index]
                corrected_coordinates.append(
                    target_parent_local[:, axis_index] + component * target_length
                )

            achieved_span = corrected_coordinates[0] - corrected_coordinates[1]
            source_span = source_child_coordinates[0] - source_child_coordinates[1]
            max_error_by_rule[rule.name] = max(
                max_error_by_rule[rule.name],
                float(np.max(np.abs(achieved_span - source_span))),
            )

        parent_index = int(parents[target_index])
        parent_global = identity if parent_index < 0 else actual_globals[:, parent_index]
        if target_index in desired_globals:
            local_rotation = (
                np.swapaxes(parent_global, -1, -2) @ desired_globals[target_index]
            )
        else:
            local_rotation = identity
        if target_index in fixed_indices:
            local_rotation = identity
        actual_globals[:, target_index] = parent_global @ local_rotation

    for rule in span_rules:
        metrics[f"lateral_span_pairs_{rule.name}"] = float(pair_count_by_rule[rule.name])
        metrics[f"lateral_span_max_error_metres_{rule.name}"] = float(
            max_error_by_rule[rule.name]
        )
    return clipped_count, metrics


def _lateral_scale_parameters(
    skeleton: ASFSkeleton,
    profile: CMUProfile,
    smpl_rest_joints: NDArray[np.float64],
) -> tuple[dict[int, tuple[int, float]], dict[str, float]]:
    source_positions = _source_rest_endpoints(skeleton)
    transform = profile.source_to_smpl
    by_joint: dict[int, tuple[int, float]] = {}
    metrics: dict[str, float] = {}
    for rule in profile.lateral_motion_scales:
        axis_index = {"x": 0, "y": 1, "z": 2}[rule.axis]
        missing = [name for name in rule.source_anchors if name not in source_positions]
        if missing:
            raise ValueError(f"lateral motion scale {rule.name!r} references unknown ASF anchors {missing}")
        source_delta = transform @ (
            source_positions[rule.source_anchors[0]] - source_positions[rule.source_anchors[1]]
        )
        target_delta = (
            smpl_rest_joints[SMPL_JOINT_INDEX[rule.smpl_anchors[0]]]
            - smpl_rest_joints[SMPL_JOINT_INDEX[rule.smpl_anchors[1]]]
        )
        source_width = abs(float(source_delta[axis_index]))
        target_width = abs(float(target_delta[axis_index]))
        if source_width < 1e-8 or target_width < 1e-8:
            raise ValueError(f"lateral motion scale {rule.name!r} has a zero projected anchor width")
        # Width ratio protects lateral motion amplitude when shaped SMPL and ASF
        # rest skeletons have different bilateral spacing.
        ratio = target_width / source_width
        metrics[f"lateral_scale_{rule.name}"] = float(ratio)
        if rule.mode == "hip_width_ratio":
            for joint_name in rule.smpl_joints:
                by_joint[SMPL_JOINT_INDEX[joint_name]] = (axis_index, ratio)
    return by_joint, metrics


def _source_rest_endpoints(skeleton: ASFSkeleton) -> dict[str, NDArray[np.float64]]:
    positions = {"root": np.asarray(skeleton.root.position, dtype=np.float64)}
    remaining = {bone.name: bone for bone in skeleton.bones}
    # As in global rotation accumulation, topological waves avoid depending on
    # source bone declaration order.
    while remaining:
        ready = [name for name in remaining if skeleton.parents[name] in positions]
        if not ready:
            raise ValueError("ASF rest hierarchy cannot be traversed from root")
        for name in ready:
            bone = remaining.pop(name)
            positions[name] = positions[skeleton.parents[name]] + bone.direction * bone.length
    return positions


def _source_posed_endpoints(
    skeleton: ASFSkeleton,
    global_rotations: dict[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    """Return posed ASF bone endpoints with the root translation removed."""
    frame_count = global_rotations["root"].shape[0]
    positions = {
        "root": np.broadcast_to(
            np.asarray(skeleton.root.position, dtype=np.float64),
            (frame_count, 3),
        ).copy()
    }
    remaining = {bone.name: bone for bone in skeleton.bones}
    while remaining:
        ready = [name for name in remaining if skeleton.parents[name] in positions]
        if not ready:
            raise ValueError("ASF posed hierarchy cannot be traversed from root")
        for name in ready:
            bone = remaining.pop(name)
            offset = np.einsum(
                "tij,j->ti",
                global_rotations[name],
                bone.direction * bone.length,
            )
            positions[name] = positions[skeleton.parents[name]] + offset
    return positions


def _root_positions(
    skeleton: ASFSkeleton,
    motion: AMCMotion,
    transform: NDArray[np.float64],
) -> NDArray[np.float64]:
    values = motion.channels["root"]
    positions = np.repeat(skeleton.root.position[None], motion.frame_count, axis=0)
    # Missing root translation channels leave the corresponding ASF rest
    # coordinate unchanged.
    for coordinate, channel in enumerate(("tx", "ty", "tz")):
        if channel in skeleton.root.order:
            positions[:, coordinate] += values[:, skeleton.root.order.index(channel)]
    return np.einsum("ij,tj->ti", transform, positions)


def _smpl_rest_skeleton(
    betas: NDArray[np.float64],
    *,
    gender: str,
    model_root: str | Path,
    device: str,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    import torch

    model = load_smpl_model(
        model_root,
        gender=gender,
        batch_size=1,
        num_betas=len(betas),
        device=device,
    )
    beta_tensor = torch.as_tensor(betas, dtype=torch.float32, device=device).view(1, -1)
    zeros3 = torch.zeros((1, 3), dtype=torch.float32, device=device)
    zeros69 = torch.zeros((1, 69), dtype=torch.float32, device=device)
    # Only neutral shaped joints and hierarchy parents are needed; gradients and
    # surface vertices would add cost without affecting retargeting.
    with torch.no_grad():
        output = model(betas=beta_tensor, body_pose=zeros69, global_orient=zeros3, transl=zeros3)
    joints = output.joints[0, : len(SMPL_JOINT_NAMES)].detach().cpu().numpy().astype(np.float64)
    parents = model.parents[: len(SMPL_JOINT_NAMES)].detach().cpu().numpy().astype(np.int64)
    return joints, parents


def _validate_profile_sources(skeleton: ASFSkeleton, profile: CMUProfile) -> None:
    available = {"root", *(bone.name for bone in skeleton.bones)}
    unknown = sorted(
        {
            source
            for mapping in profile.joint_mappings
            for source in mapping.source_joints
            if source not in available
        }
    )
    if unknown:
        raise ValueError(f"CMU profile references ASF joints that are not present: {unknown}")
    scale_anchors = {
        source
        for rule in profile.lateral_motion_scales
        for source in rule.source_anchors
    }
    unknown_anchors = sorted(scale_anchors - available)
    if unknown_anchors:
        raise ValueError(
            f"CMU lateral motion scales reference ASF joints that are not present: {unknown_anchors}"
        )
