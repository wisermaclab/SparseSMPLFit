# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

import sys
from types import SimpleNamespace

from sparse2smpl.runtime import discover_device


class _Probe:
    def cpu(self):
        return self


def _fake_torch(*, cuda: bool, mps: bool, failing: frozenset[str] = frozenset()):
    def empty(_size, *, dtype, device):
        assert dtype == "float32"
        if device in failing:
            raise RuntimeError(f"cannot initialize {device}")
        return _Probe()

    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        empty=empty,
        float32="float32",
    )


def test_device_discovery_prefers_usable_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=True))

    assert discover_device() == "cuda"


def test_device_discovery_falls_through_failed_backend(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _fake_torch(cuda=True, mps=True, failing=frozenset({"cuda"})),
    )

    assert discover_device() == "mps"


def test_device_discovery_uses_cpu_without_accelerator(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=False))

    assert discover_device() == "cpu"
