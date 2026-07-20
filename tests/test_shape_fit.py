# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

from pathlib import Path

import numpy as np
import pytest

from sparse2smpl.profile_fit import _profile_smpl_limb_lengths_torch, fit_profile_shape
from sparse2smpl.profiles import load_profile
from sparse2smpl.skeleton_data import SkeletonDataset

RTPOSE_PROFILE = Path("profiles/rtpose.yaml")
RTPOSE_DATA = Path("data/RT-Pose/Train.json")
SMPL_PROFILE = Path("profiles/smpl.yaml")
SMPL_ROOT = Path("models/smpl_models")


@pytest.mark.skipif(not RTPOSE_DATA.exists() or not SMPL_ROOT.exists(), reason="RT-Pose/SMPL data not present")
def test_fit_profile_shape_rtpose_smoke():
    profile = load_profile(RTPOSE_PROFILE)
    dataset = SkeletonDataset.load(profile, RTPOSE_DATA)
    progress_updates = []

    result = fit_profile_shape(
        dataset,
        ("0", "10"),
        model_root=SMPL_ROOT,
        genders=("male",),
        iterations=5,
        progress=lambda *values: progress_updates.append(values),
    )

    assert result.gender == "male"
    assert result.betas.shape == (10,)
    assert result.fit_metrics["profile"] == "rtpose"
    assert result.fit_metrics["shape_frame_selection"] == "neutral_pose"
    assert result.fit_metrics["shape_frame_count"] <= 80.0
    assert result.fit_metrics["mean_abs_limb_error"] >= 0.0
    assert progress_updates[0][:3] == ("shape fit (male)", 0, 5)
    assert progress_updates[-1][:3] == ("shape fit (male)", 5, 5)


@pytest.mark.skipif(not SMPL_ROOT.exists(), reason="SMPL data not present")
def test_profile_shape_fit_improves_known_beta_limb_lengths(tmp_path):
    import smplx
    import torch

    profile = load_profile(SMPL_PROFILE)
    model = smplx.create(SMPL_ROOT, model_type="smpl", gender="neutral", ext="pkl", batch_size=1)
    known_betas = torch.tensor([[0.35, -0.15, 0.1, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    with torch.no_grad():
        output = model(
            betas=known_betas,
            body_pose=torch.zeros(1, 69),
            global_orient=torch.zeros(1, 3),
            transl=torch.zeros(1, 3),
        )
        source_joints = output.joints[:, :24].detach().cpu().numpy()[0]

    data_path = tmp_path / "known_smpl.npy"
    np.save(data_path, np.repeat(source_joints[None], 4, axis=0))
    dataset = SkeletonDataset.load(profile, data_path)

    with torch.no_grad():
        target = _profile_smpl_limb_lengths_torch(model, profile, known_betas).detach().cpu().numpy()
        zero_lengths = _profile_smpl_limb_lengths_torch(model, profile, torch.zeros(1, 10)).detach().cpu().numpy()
    zero_error = float(np.mean(np.abs(zero_lengths - target)))

    result = fit_profile_shape(
        dataset,
        ("known_smpl",),
        model_root=SMPL_ROOT,
        genders=("neutral",),
        iterations=50,
    )
    fitted = np.asarray([result.fitted_limb_lengths[name] for name, _, _ in profile.shape_limb_edges])
    fitted_error = float(np.mean(np.abs(fitted - target)))

    assert fitted_error < zero_error * 0.75
