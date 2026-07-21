# Releasing SparseSMPLFit

Python wheels and source distributions must contain source code and
documentation only. SMPL, VPoser, datasets, fitted shapes, motion archives,
checkpoints, and rendered media must never be included in those artifacts.
Dataset material must not be committed to the source release either. The build
manifest and artifact checker retain explicit denials for common asset paths
and extensions as defense in depth.

## Repository and asset policy

The canonical public repository is
<https://github.com/wisermaclab/SparseSMPLFit>. Its homepage, repository, and
issue-tracker URLs are declared in `pyproject.toml` and checked in built wheel
metadata by `scripts/check_distribution.py`.

Before every release, confirm that no dataset or generated research artifact is
tracked by the release commit.

The project code is licensed under `GPL-3.0-only`; the tag workflow verifies
that the license text and SPDX package metadata are present in both release
artifacts. Bundled model and dataset terms remain separate from this code
license.

## Release procedure

1. Move the planned changes from `Unreleased` to a dated version in
   `CHANGELOG.md`, update `project.version` and `sparse2smpl.__version__`, and
   run the full test suite.
2. Build from a clean checkout:

   ```bash
   python -m pip install --upgrade build twine
   python -m build
   python -m twine check --strict dist/*
   python scripts/check_distribution.py dist --require-license
   ```

3. Install the wheel into a fresh virtual environment outside the checkout.
   Confirm `sparse-smpl-fit --help`, `visualize-smpl --help`, and built-in
   profile loading work without the repository as the current directory.
4. Create an annotated `vX.Y.Z` tag. The release-validation workflow repeats
   tests, artifact inspection, and clean-install smoke checks and uploads the
   validated artifacts for manual publication.

Do not upload to a package index from a developer worktree containing local
research assets. Publish only artifacts produced by the tag workflow.
