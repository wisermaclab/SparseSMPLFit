# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Local model checkpoint discovery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VPoserCheckpoint:
    """Discovered VPoser checkpoint metadata."""

    version: str
    path: Path


def discover_vposer_checkpoints(models_dir: str | Path = "models") -> list[VPoserCheckpoint]:
    """Find VPoser v1/v2 checkpoints in the local models directory."""
    root = Path(models_dir)
    candidates: list[VPoserCheckpoint] = []

    # VPoser releases use different checkpoint suffixes and directory names;
    # preserve the version so the appropriate decoder can be selected later.
    v1 = root / "vposer_v1_0" / "snapshots"
    if v1.exists():
        candidates.extend(VPoserCheckpoint("v1.0", path) for path in sorted(v1.glob("*.pt")))

    v2 = root / "vposer_v2_05" / "snapshots"
    if v2.exists():
        candidates.extend(VPoserCheckpoint("v2.05", path) for path in sorted(v2.glob("*.ckpt")))

    return candidates


def smpl_model_candidates(models_dir: str | Path = "models") -> list[Path]:
    """Find likely SMPL model files without assuming a vendor-specific layout."""
    root = Path(models_dir)
    patterns = ("*.pkl", "*.npz")
    found: list[Path] = []
    # Exclude VPoser files because SMPL-X accepts directories and several model
    # formats, making an unrelated checkpoint an easy false positive.
    for pattern in patterns:
        found.extend(path for path in root.glob(f"**/{pattern}") if "vposer" not in path.parts)
    return sorted(found)


def load_smpl_model(
    model_root: str | Path,
    *,
    gender: str,
    batch_size: int = 1,
    num_betas: int = 10,
    device: str = "cpu",
):
    """Load a bundled base-SMPL model using the repository-wide convention."""
    import smplx

    normalized_gender = str(gender).lower()
    if normalized_gender not in {"neutral", "male", "female"}:
        raise ValueError(f"unsupported SMPL gender {gender!r}")
    # The project exports the 24-joint, 72-axis-angle base-SMPL layout, not the
    # larger SMPL-H or SMPL-X pose spaces.
    model = smplx.create(
        str(model_root),
        model_type="smpl",
        gender=normalized_gender,
        ext="pkl",
        batch_size=int(batch_size),
        num_betas=int(num_betas),
    ).to(device)
    model.eval()
    # Geometry is differentiated with respect to pose/shape inputs only; model
    # weights are fixed assets and should never accumulate optimizer gradients.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
