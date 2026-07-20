# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Source-checkout wrapper for :mod:`sparse2smpl.visualize`."""

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from sparse2smpl.visualize import *  # noqa: F401,F403
from sparse2smpl.visualize import main


if __name__ == "__main__":
    raise SystemExit(main())
