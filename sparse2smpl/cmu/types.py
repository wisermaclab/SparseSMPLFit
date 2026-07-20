# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Typed CMU source data.

All translations and lengths are normalized to metres and all angles to radians
while parsing.  Source channel order and identifiers are retained so conversion
does not have to infer conventions from flattened arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ASFRoot:
    """Parsed ASF root channels, rest position, and orientation in normalized units."""

    # ``order`` is retained verbatim because AMC root rows follow the ASF's
    # declared channel ordering rather than a universal convention.
    order: tuple[str, ...]
    axis_order: str
    position: NDArray[np.float64]
    orientation: NDArray[np.float64]


@dataclass(frozen=True)
class ASFBone:
    """One parsed ASF bone with rest geometry, DOFs, and radian limits."""

    # Direction is unit length; physical size lives only in ``length``.
    id: int
    name: str
    direction: NDArray[np.float64]
    length: float
    axis: NDArray[np.float64]
    axis_order: str
    dof: tuple[str, ...]
    limits: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ASFSkeleton:
    """Complete parsed ASF hierarchy normalized to metres and radians."""

    source_path: Path
    name: str
    length_unit: float
    length_scale_to_m: float
    angle_unit: str
    root: ASFRoot
    bones: tuple[ASFBone, ...]
    parents: dict[str, str]

    @property
    def bone_by_name(self) -> dict[str, ASFBone]:
        """Return ASF bones keyed by their declared names."""

        return {bone.name: bone for bone in self.bones}


@dataclass(frozen=True)
class AMCMotion:
    """Dense fully-specified AMC motion normalized to metres and radians."""

    # Channels are dense (T, C) arrays after FULLY-SPECIFIED validation.
    source_path: Path
    frame_ids: NDArray[np.int64]
    channels: dict[str, NDArray[np.float64]]
    angle_unit: str
    fully_specified: bool

    @property
    def frame_count(self) -> int:
        """Return the number of parsed motion frames."""

        return int(self.frame_ids.shape[0])


@dataclass(frozen=True)
class C3DMetadata:
    """C3D fields required to validate capture timing and synchronization."""

    source_path: Path
    point_count: int
    frame_count: int
    first_frame: int
    last_frame: int
    point_rate: float
    processor: str


@dataclass(frozen=True)
class C3DTrajectories:
    """Labeled C3D point trajectories normalized to metres.

    ``labels`` retain the complete C3D label, while ``marker_names`` remove a
    Vicon subject prefix such as ``Female1:``. Missing samples are represented
    by NaN coordinates and a false entry in ``valid``.
    """

    metadata: C3DMetadata
    labels: tuple[str, ...]
    marker_names: tuple[str, ...]
    points: NDArray[np.float64]
    valid: NDArray[np.bool_]
    source_units: str
