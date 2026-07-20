# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path

from sparse2smpl.cmu.markers import resolve_marker_vertices
from sparse2smpl.cmu.profile import load_cmu_profile


def test_moshpp_provider_prefers_local_models_asset(tmp_path, monkeypatch):
    source = tmp_path / "models" / "moshpp" / "marker_vids.py"
    source.parent.mkdir(parents=True)
    source.write_text("all_marker_vids = {'smpl': {'LFWT': 123, 'RFWT': 456}}\n")
    monkeypatch.chdir(tmp_path)
    settings = load_cmu_profile(
        Path(__file__).parents[1] / "profiles" / "cmu.yaml"
    ).marker_shape_refinement

    vertices, origin = resolve_marker_vertices(settings)

    assert vertices == {"LFWT": 123, "RFWT": 456}
    assert origin == "moshpp:models/moshpp/marker_vids.py"
