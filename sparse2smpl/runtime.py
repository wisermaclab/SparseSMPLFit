# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Runtime execution-policy discovery."""

from __future__ import annotations


def discover_device() -> str:
    """Return the best usable PyTorch device available to this process.

    CUDA takes precedence over Apple MPS because it is the better-tested
    accelerator for the fitting stack. A tiny allocation verifies that an
    advertised backend can actually be initialized before it is selected.
    CPU remains the deterministic fallback.
    """

    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "fitting requires PyTorch; install the project with the 'fit' extra"
        ) from exc

    candidates: list[str] = []
    try:
        if torch.cuda.is_available():
            candidates.append("cuda")
    except (AttributeError, RuntimeError):
        pass
    try:
        mps = torch.backends.mps
        if mps.is_available():
            candidates.append("mps")
    except (AttributeError, RuntimeError):
        pass

    for candidate in candidates:
        try:
            probe = torch.empty(1, dtype=torch.float32, device=candidate)
            probe.cpu()
        except (AssertionError, RuntimeError):
            continue
        return candidate
    return "cpu"
