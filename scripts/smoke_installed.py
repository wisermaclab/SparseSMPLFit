#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Smoke-test an installed wheel while the checkout is not on ``sys.path``."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
import tempfile

import numpy as np

from sparse2smpl.amass_io import validate_amass_smpl, write_amass_smpl
from sparse2smpl.cli import build_parser
from sparse2smpl.cmu.profile import load_cmu_profile
from sparse2smpl.profiles import load_profile
from sparse2smpl.resources import (
    BUILTIN_PROFILE_NAMES,
    builtin_profile_path,
    resolve_profile_path,
)
from sparse2smpl.visualize import load_amass_sequence


def main() -> int:
    """Exercise installed resources, CLI defaults, and AMASS I/O end to end."""

    # Reading the installed distribution version proves the test is exercising
    # package metadata, not merely importing loose modules from the checkout.
    assert version("sparse-smpl-fit")
    # Package-data omissions often appear only after installation. Resolve and
    # parse every bundled profile through the same public helpers users call.
    for name in BUILTIN_PROFILE_NAMES:
        path = builtin_profile_path(name)
        assert path.is_absolute() and path.is_file()
        if name == "cmu":
            profile = load_cmu_profile(path)
            assert profile.name == "cmu_asf_amc_base_smpl"
            camera = profile.visualization_reference_camera
            assert camera is not None
            assert camera.calibrated is False
            assert camera.frame == "model_world"
        else:
            assert load_profile(path).name == name
        assert resolve_profile_path(name) == path

    # Confirm a generic source command resolves its explicit YAML profile to an
    # installed resource; the command itself must not select a dataset.
    args = build_parser().parse_args(
        [
            "inspect",
            "source",
            "--skeleton",
            "subject.asf",
            "--motion",
            "motion.amc",
            "--profile",
            "cmu",
        ]
    )
    assert args.profile == builtin_profile_path("cmu")

    # A minimal two-frame motion exercises writing, validation, visualization,
    # and pickle-free loading without requiring proprietary SMPL model files.
    with tempfile.TemporaryDirectory() as directory:
        motion_path = Path(directory) / "sequence.npz"
        write_amass_smpl(
            motion_path,
            poses=np.zeros((2, 72), dtype=np.float64),
            trans=np.zeros((2, 3), dtype=np.float64),
            betas=np.zeros(10, dtype=np.float64),
            gender="neutral",
            mocap_framerate=30.0,
            times=np.asarray([0.0, 1.0 / 30.0]),
            world_up_axis="z",
            world_forward_axis="-y",
        )
        summary = validate_amass_smpl(motion_path)
        sequence = load_amass_sequence(motion_path)
        # allow_pickle=False is part of the public archive safety contract and
        # will fail if a future field is accidentally stored as an object array.
        with np.load(motion_path, allow_pickle=False) as archive:
            assert {
                "poses",
                "trans",
                "betas",
                "gender",
                "mocap_framerate",
                "times",
                "mocap_time_length",
                "world_up_axis",
                "world_forward_axis",
            } <= set(archive.files)
            np.testing.assert_allclose(archive["times"], [0.0, 1.0 / 30.0])
            assert float(archive["mocap_time_length"]) == 2.0 / 30.0
            assert archive["world_up_axis"].item() == "z"
            assert archive["world_forward_axis"].item() == "-y"
        # The validator and visualization loader must agree on timing and frame
        # count; otherwise a wheel can install cleanly but misplay sequences.
        assert summary["mocap_framerate"] == 30.0
        assert sequence.mocap_framerate == 30.0
        np.testing.assert_allclose(sequence.times, [0.0, 1.0 / 30.0])
        assert sequence.frame_count == 2
    print("installed distribution smoke test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
