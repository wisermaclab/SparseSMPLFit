# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""CMU ASF/AMC to AMASS-style base-SMPL conversion."""

# Re-export only the stable CMU conversion surface; parser and retargeting helper
# internals remain available from their defining modules for advanced use.
from .amc import parse_amc
from .asf import parse_asf
from .c3d import read_c3d_metadata, read_c3d_trajectories
from .profile import CMUProfile, load_cmu_profile, load_source_retarget_profile
from .retarget import RetargetedSMPL, retarget_to_smpl

__all__ = [
    "CMUProfile",
    "RetargetedSMPL",
    "load_cmu_profile",
    "load_source_retarget_profile",
    "parse_amc",
    "parse_asf",
    "read_c3d_metadata",
    "read_c3d_trajectories",
    "retarget_to_smpl",
]
