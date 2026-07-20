# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Small dependency-free progress reporting for command-line fitting."""

from __future__ import annotations

from collections.abc import Callable
import sys
from typing import TextIO


ProgressCallback = Callable[[str, int, int, str | None], None]


class ProgressBar:
    """Render throttled single-line progress bars to a text stream."""

    def __init__(self, stream: TextIO | None = None, *, width: int = 24) -> None:
        self.stream = sys.stderr if stream is None else stream
        self.width = width
        self._label: str | None = None
        self._percent = -1
        self._line_length = 0

    def __call__(
        self,
        label: str,
        current: int,
        total: int,
        detail: str | None = None,
    ) -> None:
        if total <= 0:
            raise ValueError("progress total must be positive")
        completed = min(max(int(current), 0), int(total))
        percent = int(100 * completed / total)
        if label == self._label and percent == self._percent and completed < total:
            return
        if self._label is not None and label != self._label:
            self.stream.write("\n")
            self._line_length = 0
        filled = min(self.width, int(self.width * completed / total))
        bar = "#" * filled + "-" * (self.width - filled)
        line = f"{label} [{bar}] {completed}/{total} ({percent:3d}%)"
        if detail:
            line += f" {detail}"
        padding = " " * max(0, self._line_length - len(line))
        self.stream.write(f"\r{line}{padding}")
        self.stream.flush()
        self._label = label
        self._percent = percent
        self._line_length = len(line)
        if completed == total:
            self.stream.write("\n")
            self.stream.flush()
            self._label = None
            self._percent = -1
            self._line_length = 0
