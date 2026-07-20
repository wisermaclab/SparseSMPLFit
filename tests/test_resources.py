# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path

import pytest

from sparse2smpl.cmu.profile import load_cmu_profile
from sparse2smpl.profiles import load_profile
from sparse2smpl.resources import (
    BUILTIN_PROFILE_NAMES,
    builtin_profile_path,
    resolve_profile_path,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", BUILTIN_PROFILE_NAMES)
def test_builtin_profiles_match_editable_repository_profiles(name):
    bundled = builtin_profile_path(name)
    editable = REPOSITORY_ROOT / "profiles" / f"{name}.yaml"

    assert bundled.is_absolute()
    assert bundled.read_bytes() == editable.read_bytes()


@pytest.mark.parametrize("name", ("mmradarpose", "rtpose", "smpl"))
def test_builtin_generic_profiles_load(name):
    assert load_profile(builtin_profile_path(name)).name == name


def test_builtin_cmu_profile_loads():
    assert load_cmu_profile(builtin_profile_path("cmu")).name == "cmu_asf_amc_base_smpl"


def test_profile_reference_accepts_builtin_names_and_existing_custom_paths(tmp_path):
    assert resolve_profile_path("rtpose") == builtin_profile_path("rtpose")
    assert resolve_profile_path("cmu.yaml") == builtin_profile_path("cmu")

    custom = tmp_path / "cmu.yaml"
    custom.write_text("name: custom\n")
    assert resolve_profile_path(custom) == custom


@pytest.mark.parametrize("name", ("", "unknown", "../cmu"))
def test_builtin_profile_rejects_unknown_names(name):
    with pytest.raises(ValueError, match="unknown built-in profile"):
        builtin_profile_path(name)
