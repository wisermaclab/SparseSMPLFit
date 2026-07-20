# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Strict fully-specified AMC parser."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import AMCMotion, ASFSkeleton


def parse_amc(path: str | Path, skeleton: ASFSkeleton) -> AMCMotion:
    """Parse AMC frames using channel declarations from a related ASF skeleton."""
    source_path = Path(path)
    lines = [line.split("#", 1)[0].strip() for line in source_path.read_text().splitlines()]
    lines = [line for line in lines if line]
    # Directives apply to the entire file and may appear before the first frame.
    directives = {line[1:].strip().upper() for line in lines if line.startswith(":")}
    fully_specified = "FULLY-SPECIFIED" in directives
    if not fully_specified:
        raise ValueError("only :FULLY-SPECIFIED AMC files are supported")
    if "DEGREES" in directives and "RADIANS" in directives:
        raise ValueError("AMC cannot declare both :DEGREES and :RADIANS")
    degrees = "RADIANS" not in directives and (
        "DEGREES" in directives or skeleton.angle_unit == "degrees"
    )

    # The ASF, rather than AMC row width, is authoritative for channel order.
    expected: dict[str, tuple[str, ...]] = {"root": skeleton.root.order}
    expected.update({bone.name: bone.dof for bone in skeleton.bones if bone.dof})
    frame_ids: list[int] = []
    frames: list[dict[str, np.ndarray]] = []
    current: dict[str, np.ndarray] | None = None
    for line in lines:
        if line.startswith(":"):
            continue
        # An integer line starts a new frame; validate the prior frame before
        # accepting any part of the next one.
        if line.isdigit() or (line.startswith("-") and line[1:].isdigit()):
            if current is not None:
                _validate_frame(current, expected, frame_ids[-1])
                frames.append(current)
            frame_id = int(line)
            if frame_ids and frame_id <= frame_ids[-1]:
                raise ValueError("AMC frame ids must be strictly increasing")
            if frame_ids and frame_id != frame_ids[-1] + 1:
                raise ValueError(
                    "AMC frame ids must be contiguous; explicit resampling is not implemented"
                )
            frame_ids.append(frame_id)
            current = {}
            continue
        if current is None:
            raise ValueError(f"AMC channel data appears before a frame id: {line!r}")
        tokens = line.split()
        name = tokens[0]
        if name not in expected:
            raise ValueError(f"unknown AMC joint {name!r}")
        if name in current:
            raise ValueError(f"duplicate AMC joint {name!r} in frame {frame_ids[-1]}")
        channels = expected[name]
        if len(tokens) - 1 != len(channels):
            raise ValueError(
                f"AMC joint {name!r} in frame {frame_ids[-1]} has {len(tokens)-1} values; "
                f"expected {len(channels)} for {channels}"
            )
        values = np.asarray([float(value) for value in tokens[1:]], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"AMC joint {name!r} contains non-finite values")
        # Normalize translations to metres and rotations to radians at the input
        # boundary so downstream retargeting uses one unit convention.
        normalized = values.copy()
        for index, channel in enumerate(channels):
            if channel.startswith("t"):
                normalized[index] *= skeleton.length_scale_to_m
            elif degrees:
                normalized[index] = np.radians(normalized[index])
        current[name] = normalized
    if current is not None:
        _validate_frame(current, expected, frame_ids[-1])
        frames.append(current)
    if not frames:
        raise ValueError("AMC contains no frames")

    # Convert frame dictionaries into dense per-joint arrays only after every
    # fully-specified frame has passed structural validation.
    channels = {
        name: np.stack([frame[name] for frame in frames], axis=0).astype(np.float64)
        for name in expected
    }
    return AMCMotion(
        source_path=source_path,
        frame_ids=np.asarray(frame_ids, dtype=np.int64),
        channels=channels,
        angle_unit="degrees" if degrees else "radians",
        fully_specified=fully_specified,
    )


def _validate_frame(frame: dict[str, np.ndarray], expected: dict[str, tuple[str, ...]], frame_id: int) -> None:
    missing = sorted(set(expected) - frame.keys())
    if missing:
        raise ValueError(f"AMC frame {frame_id} is missing fully-specified joints: {missing}")
