# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Shared shape fitting result serialization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .amass_io import _atomic_savez_compressed
from .limbs import LimbLengthSummary


@dataclass(frozen=True)
class ShapeFitResult:
    """Result of fitting one subject shape."""

    betas: NDArray[np.float64]
    gender: str
    source_sequences: tuple[str, ...]
    limb_length_observations: LimbLengthSummary
    fitted_limb_lengths: dict[str, float]
    fit_metrics: dict[str, float]


def save_shape_result(result: ShapeFitResult, output_path: str | Path) -> None:
    """Save a Stage-1 shape artifact in a compact npz format."""
    path = Path(output_path)
    if path.suffix != ".npz":
        raise ValueError("shape output path must end in .npz")

    betas = np.asarray(result.betas, dtype=np.float64).reshape(-1)
    if betas.shape != (10,) or not np.all(np.isfinite(betas)):
        raise ValueError("shape betas must contain ten finite coefficients")
    gender = str(result.gender).lower()
    if gender not in {"neutral", "male", "female"}:
        raise ValueError("shape gender must be neutral, male, or female")

    # One shared ordering keeps observed and fitted arrays aligned; the names
    # stored beside them make the NPZ self-describing.
    limb_names = tuple(result.fitted_limb_lengths)
    observed = np.asarray(
        [result.limb_length_observations.median[name] for name in limb_names], dtype=np.float64
    )
    fitted = np.asarray([result.fitted_limb_lengths[name] for name in limb_names], dtype=np.float64)
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(fitted)):
        raise ValueError("shape limb lengths must be finite")
    # JSON stores metric names without object arrays, preserving pickle-free NPZ
    # loading while rejecting non-standard NaN and Infinity values.
    try:
        fit_metrics = json.dumps(result.fit_metrics, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("shape fit_metrics must contain no NaN/Infinity") from exc

    # Reuse the same atomic writer as motion archives so interrupted fitting
    # cannot leave a partial subject-shape artifact.
    _atomic_savez_compressed(
        path,
        {
            "betas": betas,
            "gender": np.asarray(gender),
            "source_sequences": np.asarray(result.source_sequences).astype(str),
            "limb_names": np.asarray(limb_names).astype(str),
            "limb_length_observations": observed,
            "fitted_limb_lengths": fitted,
            "fit_metrics": np.asarray(fit_metrics),
        },
    )
