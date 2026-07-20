# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Sparse skeleton limb length summaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LimbLengthSummary:
    """Robust limb statistics across one or more sequences."""

    # Median and median absolute deviation drive robust fitting; mean is kept
    # for reporting and comparison with conventional summary statistics.
    count: int
    median: dict[str, float]
    mean: dict[str, float]
    mad: dict[str, float]
    # Selection metadata makes a saved shape fit auditable when only a neutral
    # subset rather than every source frame contributed to the estimate.
    frame_ids: tuple[str, ...] = ()
    selection_mode: str = "all"
