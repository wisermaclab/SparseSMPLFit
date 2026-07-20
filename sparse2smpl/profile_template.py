# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Generate starter skeleton profile YAML files."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class SkeletonDefinition:
    """Named skeleton joints plus parent-child connectivity."""

    joints: tuple[str, ...]
    edges: tuple[tuple[str, str, str], ...]
    tree_lines: tuple[str, ...]


def load_skeleton_definition(path: str | Path, *, source_format: str) -> SkeletonDefinition:
    """Load a kinematic skeleton definition from a supported source format."""
    fmt = source_format.lower()
    if fmt == "bvh":
        return parse_bvh_skeleton(Path(path).read_text())
    raise ValueError(f"unsupported skeleton source format {source_format!r}")


def parse_bvh_skeleton(text: str) -> SkeletonDefinition:
    """Parse the named joint hierarchy from a BVH file."""
    # Tokenizing braces separately is enough for hierarchy extraction; offsets,
    # channels, and motion samples do not affect parent-child connectivity.
    tokens = _bvh_tokens(text)
    if not tokens:
        raise ValueError("empty BVH input")

    joints: list[str] = []
    raw_edges: list[tuple[str, str]] = []
    children: dict[str, list[str]] = {}
    stack: list[str] = []
    pending_joint: str | None = None
    ignore_end_site_depth = 0
    index = 0
    while index < len(tokens):
        token = tokens[index]
        upper = token.upper()
        if upper == "MOTION":
            break
        # End Sites have no named joint and therefore cannot become profile
        # targets or source edges.
        if ignore_end_site_depth:
            if token == "{":
                ignore_end_site_depth += 1
            elif token == "}":
                ignore_end_site_depth -= 1
            index += 1
            continue
        if upper == "END" and index + 1 < len(tokens) and tokens[index + 1].upper() == "SITE":
            index += 2
            if index < len(tokens) and tokens[index] == "{":
                ignore_end_site_depth = 1
                index += 1
            continue
        if upper in {"ROOT", "JOINT"}:
            if index + 1 >= len(tokens):
                raise ValueError(f"BVH {token} missing joint name")
            joint = tokens[index + 1]
            if joint in children:
                raise ValueError(f"duplicate BVH joint name {joint!r}")
            parent = stack[-1] if stack else None
            joints.append(joint)
            children[joint] = []
            if parent is not None:
                raw_edges.append((parent, joint))
                children[parent].append(joint)
            pending_joint = joint
            index += 2
            continue
        if token == "{":
            if pending_joint is not None:
                stack.append(pending_joint)
                pending_joint = None
            index += 1
            continue
        if token == "}":
            if stack:
                stack.pop()
            index += 1
            continue
        index += 1

    if not joints:
        raise ValueError("BVH hierarchy did not contain ROOT or JOINT entries")
    # Edge names become YAML keys, so make them deterministic and unique even
    # when sanitizing unusual BVH joint names produces collisions.
    edge_names = _unique_edge_names(raw_edges)
    roots = [joint for joint in joints if all(joint != child for _, child in raw_edges)]
    tree_lines = tuple(_tree_lines(root, children) for root in roots)
    return SkeletonDefinition(
        joints=tuple(joints),
        edges=tuple((name, parent, child) for name, (parent, child) in zip(edge_names, raw_edges, strict=True)),
        tree_lines=tuple(line for block in tree_lines for line in block),
    )


def render_profile_template(
    skeleton: SkeletonDefinition,
    *,
    name: str,
    dataset_loader: str = "npy_sequence",
) -> str:
    """Render an incomplete YAML profile starter for manual completion."""
    # The generated YAML is deliberately incomplete: explicit TODOs prevent a
    # syntactically valid template from being mistaken for a reviewed mapping.
    lines: list[str] = [
        f"name: {_yaml_string(name)}",
        "",
        "# Generated starter profile. Review every TODO before fitting.",
        "dataset:",
        f"  loader: {_yaml_string(dataset_loader)}",
        "  # TODO: set filename_regex, subject_from, frame_rate, layouts, or",
        "  # subject_groups if the selected loader needs them.",
        "",
        "fit_defaults:",
        "  shape_iterations: 300",
        "  pose_iterations: 250",
        "",
        "pose_analysis:",
        "  # Enable for noisy positional sources that need quality analysis/refitting.",
        "  enabled: true",
        "  # Enable only after reviewing the transformed camera-horizontal axis.",
        "  side_swap_detection: false",
        "  camera_horizontal_axis: 0",
        "  side_profile_max_shoulder_projection_ratio: 0.5",
        "  side_profile_bbox_width_ratio: 1.0",
        "  side_swap_vposer_energy_margin: 3.0",
        "",
        "robust_fitting:",
        "  isolated_target_weight: 0.15",
        "  max_downweighted_run: 2",
        "  temporal_gap_factor: 2.0",
        "",
        "joint_names:",
    ]
    for idx, joint in enumerate(skeleton.joints):
        lines.append(f"  {idx}: {_yaml_string(joint)}")

    lines.extend(
        [
            "",
            "coordinate_transform:",
            "  # TODO: map source coordinates into SMPL coordinates.",
            "  # Output point = input[axes] * signs.",
            "  axes: [0, 1, 2]",
            "  signs: [1, 1, 1]",
            "",
            "source_edges:",
            "  # Source-skeleton connectivity used for diagnosis and plots.",
            "  #",
            "  # Source kinematic tree:",
        ]
    )
    for line in skeleton.tree_lines:
        lines.append(f"  # {line}")
    if not skeleton.edges:
        lines.append("  []")
    else:
        for edge in skeleton.edges:
            lines.append(f"  - {_yaml_inline_list(edge)}")

    lines.extend(
        [
            "",
            "shape_limb_edges:",
            "  # TODO: add [name, start_target, end_target] entries using target names.",
            "  []",
            "",
            "shape_frame_selection:",
            "  # TODO: switch to neutral_pose or frame_ids if all frames are not suitable.",
            "  mode: all",
            "",
            "symmetric_limb_pairs:",
            "  # TODO: add [left_limb_name, right_limb_name] pairs from shape_limb_edges.",
            "  []",
            "",
            "targets:",
            "  # TODO: map observed source joints to SMPL joints or mesh vertices.",
            "  # Example:",
            "  # - name: pelvis",
            "  #   source: {kind: joint, joint: Hips}",
            "  #   smpl: {kind: joint, joint: pelvis}",
            "  []",
            "",
            "vector_alignments:",
            "  # TODO: add direction constraints for endpoint targets if needed.",
            "  []",
            "",
            "root_initialization:",
            "  # TODO: replace these with target names defined above.",
            "  pelvis: TODO_PELVIS_TARGET",
            "  up: [TODO_PELVIS_TARGET, TODO_UP_TARGET]",
            "  left_pairs: []",
            "",
            "keypoint_weights:",
            "  # TODO: include every target name with a positive relative weight.",
            "  {}",
            "",
            "bad_frame_limb_bounds:",
            "  # Diagnosis-only limb ratio bounds.",
            "  default: [0.55, 1.8181818181818181]",
            "  exclude: []",
            "  limbs: {}",
            "",
            "fixed_smpl_joints:",
            "  # TODO: add weakly observed SMPL local joints to regularize toward identity.",
            "  []",
            "",
        ]
    )
    return "\n".join(lines)


def _bvh_tokens(text: str) -> list[str]:
    return re.findall(r"[{}]|[^\s{}]+", text)


def _unique_edge_names(edges: list[tuple[str, str]]) -> tuple[str, ...]:
    counts: dict[str, int] = {}
    names = []
    for parent, child in edges:
        base = f"{_slug(parent)}_{_slug(child)}".strip("_") or "edge"
        count = counts.get(base, 0) + 1
        counts[base] = count
        names.append(base if count == 1 else f"{base}_{count}")
    return tuple(names)


def _slug(value: str) -> str:
    text = re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_").lower()
    return text or "joint"


def _tree_lines(root: str, children: dict[str, list[str]]) -> tuple[str, ...]:
    lines = [root]
    _append_tree_children(lines, root, children, "")
    return tuple(lines)


def _append_tree_children(
    lines: list[str],
    parent: str,
    children: dict[str, list[str]],
    prefix: str,
) -> None:
    child_items = children.get(parent, [])
    for idx, child in enumerate(child_items):
        last = idx == len(child_items) - 1
        # ASCII tree comments make manual mapping review easier without adding
        # machine-readable semantics to the profile.
        connector = "`-- " if last else "|-- "
        lines.append(f"{prefix}{connector}{child}")
        _append_tree_children(lines, child, children, prefix + ("    " if last else "|   "))


def _yaml_string(value: str) -> str:
    return json.dumps(value)


def _yaml_inline_list(values: tuple[str, ...]) -> str:
    return "[" + ", ".join(_yaml_string(value) for value in values) + "]"
