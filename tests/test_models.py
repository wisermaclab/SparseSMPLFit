# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path

import pytest

from sparse2smpl.models import discover_vposer_checkpoints, smpl_model_candidates

MODELS = Path("models")


@pytest.mark.skipif(not MODELS.exists(), reason="models directory not present")
def test_discovers_local_vposer_checkpoints():
    checkpoints = discover_vposer_checkpoints(MODELS)

    assert any(checkpoint.version == "v1.0" for checkpoint in checkpoints)
    assert any(checkpoint.version == "v2.05" for checkpoint in checkpoints)


@pytest.mark.skipif(not MODELS.exists(), reason="models directory not present")
def test_smpl_candidates_are_separate_from_vposer():
    candidates = smpl_model_candidates(MODELS)

    assert all("vposer" not in candidate.parts for candidate in candidates)
