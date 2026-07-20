# Contributing to SparseSMPLFit

SparseSMPLFit accepts focused fixes, tests, documentation improvements, and
well-scoped support for additional skeleton formats. Keep licensed models,
datasets, checkpoints, generated motion archives, and rendered media out of
commits and release artifacts.

Contributions to this repository are distributed under the project's
`GPL-3.0-only` license. Include this notice in new project-owned source files:

```text
# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University
```

## Development environment

Python 3.10 or newer is required. Create an isolated environment and install
the package with fitting and development dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[fit,dev]"
```

The `dev` extra installs pytest and the distribution build/check tools. Use
`python -m pytest` instead of relying on a globally installed `pytest`
executable so tests always run with the active environment's interpreter.

## Running tests

Run the complete suite from the repository root:

```bash
python -m pytest -q
```

Useful focused commands include:

```bash
# One test module
python -m pytest tests/test_cmu_conversion.py -q

# One test by node ID
python -m pytest \
  tests/test_cmu_conversion.py::test_amass_one_frame_clip_has_one_sampling_interval_duration \
  -q

# Tests whose names contain a term
python -m pytest -k amass -q

# Stop after the first failure and show local variables
python -m pytest -x -l
```

Tests that require locally acquired SMPL models, VPoser checkpoints, or sample
datasets skip themselves when those assets are unavailable. A skipped
asset-dependent test is not evidence that the corresponding integration works;
run it with properly licensed local assets before changing fitting or rendering
behavior.

Do not make tests depend on network access or machine-specific absolute paths.
Prefer pytest's `tmp_path` fixture for generated files and keep small synthetic
fixtures inside the test that uses them.

## Output compatibility

Changes to motion serialization must preserve the validated AMASS-style
base-SMPL contract documented in the README. In particular, test array shapes,
finite numeric values, pickle-free NPZ loading, coordinate metadata, and the
relationship between frame count, `mocap_framerate`, `times`, and
`mocap_time_length`.

Converted NPZ files must always use the AMASS Z-up, -Y-forward world. If a
fitter or source adapter works in another supported frame, rotate the global
root orientation, translation, and every persisted world-space diagnostic at
serialization; changing only the axis metadata is invalid. Include the shaped
SMPL pelvis-pivot correction in `trans`, and test the reconstructed surface—not
only the numeric root and translation arrays.

Validate an example output with:

```bash
sparse-smpl-fit inspect amass path/to/sequence.npz
```

## Before submitting a change

Run the test suite and, when packaging metadata or included files change, the
distribution checks:

```bash
python -m pytest -q
python -m build
python -m twine check --strict dist/*
python scripts/check_distribution.py dist
```

Update `CHANGELOG.md` for user-visible behavior. Follow `RELEASING.md` for the
additional license, artifact, clean-install, and tag checks required for a
public release.
