# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from io import StringIO

import pytest

from sparse2smpl.progress import ProgressBar


def test_progress_bar_reports_percentage_detail_and_completion():
    stream = StringIO()
    progress = ProgressBar(stream, width=10)

    progress("shape fit", 0, 4)
    progress("shape fit", 1, 4, "loss=0.25")
    progress("shape fit", 4, 4, "loss=0.01")

    output = stream.getvalue()
    assert "shape fit [----------] 0/4 (  0%)" in output
    assert "shape fit [##--------] 1/4 ( 25%) loss=0.25" in output
    assert "shape fit [##########] 4/4 (100%) loss=0.01\n" in output


def test_progress_bar_requires_positive_total():
    with pytest.raises(ValueError, match="total must be positive"):
        ProgressBar(StringIO())("fit", 0, 0)
