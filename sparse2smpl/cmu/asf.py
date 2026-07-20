# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Parser for the Acclaim Skeleton File subset used by CMU."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from .profile import CMUProfile, resolve_length_scale_to_m
from .types import ASFBone, ASFRoot, ASFSkeleton


# ASF limits can wrap across lines, so extract parenthesized pairs from each
# complete bone block rather than attempting a line-oriented parse.
_LIMIT_RE = re.compile(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)")


def parse_asf(path: str | Path, profile: CMUProfile) -> ASFSkeleton:
    """Parse ASF hierarchy and normalize physical values for a CMU profile."""
    source_path = Path(path)
    lines = [_clean_line(line) for line in source_path.read_text(errors="strict").splitlines()]
    lines = [line for line in lines if line]
    sections = _split_sections(lines)

    # Physical and angular units are normalized while parsing and retained as
    # metadata only for provenance.
    units = _key_values(sections.get("units", ()))
    length_unit = float(_one(units, "length", default="1.0"))
    angle_unit = _one(units, "angle", default="deg").lower()
    if angle_unit not in {"deg", "degree", "degrees", "rad", "radian", "radians"}:
        raise ValueError(f"unsupported ASF angle unit {angle_unit!r}")
    degrees = angle_unit.startswith("deg")
    length_scale_to_m = resolve_length_scale_to_m(profile, length_unit)

    # Channel order is semantically significant in Acclaim and is preserved for
    # AMC decoding rather than replaced with an assumed XYZ order.
    root_values = _key_values(sections.get("root", ()))
    root_order = tuple(token.lower() for token in _many(root_values, "order"))
    if not root_order or any(token not in {"tx", "ty", "tz", "rx", "ry", "rz"} for token in root_order):
        raise ValueError("ASF root order must contain supported translation/rotation channels")
    if len(root_order) != len(set(root_order)):
        raise ValueError("ASF root order contains duplicate channels")
    root_axis = _one(root_values, "axis").upper()
    _validate_axis_order(root_axis, "root")
    root_position = _float_vector(_many(root_values, "position"), 3, "root position") * length_scale_to_m
    root_orientation = _float_vector(_many(root_values, "orientation"), 3, "root orientation")
    if degrees:
        root_orientation = np.radians(root_orientation)
    root = ASFRoot(root_order, root_axis, root_position, root_orientation)

    bones = _parse_bones(sections.get("bonedata", ()), length_scale_to_m, degrees)
    parents = _parse_hierarchy(sections.get("hierarchy", ()), bones)
    name_values = sections.get("name", ())
    name = name_values[0].split()[0] if name_values else source_path.stem
    return ASFSkeleton(
        source_path=source_path,
        name=name,
        length_unit=length_unit,
        length_scale_to_m=length_scale_to_m,
        angle_unit="degrees" if degrees else "radians",
        root=root,
        bones=bones,
        parents=parents,
    )


def _parse_bones(lines: tuple[str, ...], scale: float, degrees: bool) -> tuple[ASFBone, ...]:
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        lower = line.lower()
        if lower == "begin":
            if current is not None:
                raise ValueError("nested begin in ASF bonedata")
            current = []
        elif lower == "end":
            if current is None:
                raise ValueError("end without begin in ASF bonedata")
            blocks.append(current)
            current = None
        elif current is not None:
            current.append(line)
    if current is not None:
        raise ValueError("unterminated ASF bone block")
    if not blocks:
        raise ValueError("ASF contains no bone definitions")

    # Parse blocks first, then enforce identity constraints across the complete
    # collection because names and numeric IDs must both be unique.
    bones = tuple(_parse_bone(block, scale, degrees) for block in blocks)
    names = [bone.name for bone in bones]
    ids = [bone.id for bone in bones]
    if len(names) != len(set(names)):
        raise ValueError("ASF contains duplicate bone names")
    if len(ids) != len(set(ids)):
        raise ValueError("ASF contains duplicate bone ids")
    return bones


def _parse_bone(lines: list[str], scale: float, degrees: bool) -> ASFBone:
    values = _key_values(tuple(line for line in lines if not line.startswith("(")))
    bone_id = int(_one(values, "id"))
    name = _one(values, "name")
    direction = _float_vector(_many(values, "direction"), 3, f"direction for {name}")
    norm = float(np.linalg.norm(direction))
    if norm < 1e-10:
        raise ValueError(f"bone {name} has a zero direction")
    # ASF stores a unit direction plus a separate length; normalizing prevents
    # malformed direction magnitudes from scaling the bone twice.
    direction = direction / norm
    length = float(_one(values, "length")) * scale
    if not np.isfinite(length) or length < 0.0:
        raise ValueError(f"bone {name} has invalid length")
    axis_values = _many(values, "axis")
    if len(axis_values) != 4:
        raise ValueError(f"axis for {name} must contain three angles and an order")
    axis = np.asarray([float(value) for value in axis_values[:3]], dtype=np.float64)
    if degrees:
        axis = np.radians(axis)
    axis_order = axis_values[3].upper()
    _validate_axis_order(axis_order, name)
    dof = tuple(token.lower() for token in values.get("dof", ()))
    if any(token not in {"rx", "ry", "rz"} for token in dof) or len(dof) != len(set(dof)):
        raise ValueError(f"bone {name} has invalid or duplicate DOF channels {dof}")
    limit_values = [tuple(float(value) for value in match) for match in _LIMIT_RE.findall(" ".join(lines))]
    if limit_values and len(limit_values) != len(dof):
        raise ValueError(f"bone {name} has {len(dof)} DOFs but {len(limit_values)} limits")
    limits = np.asarray(limit_values, dtype=np.float64)
    if degrees and limits.size:
        limits = np.radians(limits)
    return ASFBone(
        id=bone_id,
        name=name,
        direction=direction,
        length=length,
        axis=axis,
        axis_order=axis_order,
        dof=dof,
        limits=tuple(tuple(float(value) for value in row) for row in limits),
    )


def _parse_hierarchy(lines: tuple[str, ...], bones: tuple[ASFBone, ...]) -> dict[str, str]:
    known = {bone.name for bone in bones}
    parents: dict[str, str] = {}
    inside = False
    for line in lines:
        lower = line.lower()
        if lower == "begin":
            inside = True
            continue
        if lower == "end":
            inside = False
            continue
        if not inside:
            continue
        tokens = line.split()
        if len(tokens) < 2:
            raise ValueError(f"malformed ASF hierarchy line: {line!r}")
        parent = tokens[0]
        if parent != "root" and parent not in known:
            raise ValueError(f"unknown ASF hierarchy parent {parent!r}")
        for child in tokens[1:]:
            if child not in known:
                raise ValueError(f"unknown ASF hierarchy child {child!r}")
            if child in parents:
                raise ValueError(f"ASF bone {child!r} has more than one parent")
            parents[child] = parent
    missing = sorted(known - parents.keys())
    if missing:
        raise ValueError(f"ASF hierarchy does not parent bones: {missing}")
    # Walk every parent chain to prove it terminates at root and contains no
    # cycles before forward kinematics uses it.
    for bone in known:
        visited: set[str] = set()
        current = bone
        while current != "root":
            if current in visited:
                raise ValueError(f"cycle in ASF hierarchy involving {current!r}")
            visited.add(current)
            current = parents[current]
    return parents


def _split_sections(lines: list[str]) -> dict[str, tuple[str, ...]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in lines:
        if line.startswith(":"):
            tokens = line[1:].split(maxsplit=1)
            current = tokens[0].lower()
            if current in sections:
                raise ValueError(f"duplicate ASF section :{current}")
            sections[current] = []
            if len(tokens) == 2:
                sections[current].append(tokens[1])
        elif current is not None:
            sections[current].append(line)
    # These sections are the minimum needed for unit-aware kinematics.
    for required in ("units", "root", "bonedata", "hierarchy"):
        if required not in sections:
            raise ValueError(f"ASF is missing :{required}")
    return {key: tuple(value) for key, value in sections.items()}


def _key_values(lines: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    values: dict[str, tuple[str, ...]] = {}
    for line in lines:
        tokens = line.split()
        if not tokens or tokens[0].lower() in {"begin", "end"}:
            continue
        key = tokens[0].lower()
        if key in values:
            continue
        values[key] = tuple(tokens[1:])
    return values


def _one(values: dict[str, tuple[str, ...]], key: str, default: str | None = None) -> str:
    tokens = values.get(key)
    if tokens is None:
        if default is not None:
            return default
        raise ValueError(f"ASF field {key!r} is missing")
    if len(tokens) != 1:
        raise ValueError(f"ASF field {key!r} must have one value")
    return tokens[0]


def _many(values: dict[str, tuple[str, ...]], key: str) -> tuple[str, ...]:
    if key not in values:
        raise ValueError(f"ASF field {key!r} is missing")
    return values[key]


def _float_vector(values: tuple[str, ...], size: int, label: str) -> np.ndarray:
    if len(values) != size:
        raise ValueError(f"{label} must contain {size} values")
    result = np.asarray([float(value) for value in values], dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} contains non-finite values")
    return result


def _validate_axis_order(order: str, label: str) -> None:
    if len(order) != 3 or set(order.upper()) != {"X", "Y", "Z"}:
        raise ValueError(f"axis order for {label} must be a permutation of XYZ")


def _clean_line(line: str) -> str:
    return line.split("#", 1)[0].strip()
