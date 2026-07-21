#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Inspect release artifacts for completeness and accidental asset leakage."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised by the Python 3.10 CI job
    import tomli as tomllib


# These directories contain local environments, research inputs, or generated
# results. Their presence in either artifact is treated as a release failure,
# even when an individual file extension would otherwise look harmless.
FORBIDDEN_DIRECTORY_NAMES = {
    ".venv",
    "__pycache__",
    "data",
    "models",
    "renders",
    "sample-data",
    "subject_shapes",
}
# Model weights, array dumps, and media are both large and commonly governed by
# licenses that differ from the GPL-licensed package code.
FORBIDDEN_SUFFIXES = {
    ".avi",
    ".ckpt",
    ".gif",
    ".jpg",
    ".jpeg",
    ".mov",
    ".mp4",
    ".npy",
    ".npz",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
    ".png",
    ".webm",
    ".pyc",
}
BUILTIN_PROFILES = ("cmu", "mmradarpose", "rtpose", "smpl")
LICENSE_NAMES = ("LICENSE", "LICENSE.txt", "LICENSE.md")


@dataclass(frozen=True)
class Artifact:
    """Archive path, member sizes, and decoded metadata needed for release checks."""

    path: Path
    members: dict[str, int]
    # Only metadata files needed by later checks are decoded. Keeping the rest
    # as member names and sizes avoids loading a whole archive into memory.
    text: dict[str, str]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist_dir", type=Path, nargs="?", default=Path("dist"))
    parser.add_argument(
        "--require-license",
        action="store_true",
        help="require a root code license in the source and both artifacts",
    )
    parser.add_argument(
        "--max-artifact-bytes",
        type=int,
        default=10_000_000,
        help="reject unexpectedly large release artifacts (default: 10 MB)",
    )
    parser.add_argument(
        "--expected-version",
        help="require this version (the release workflow passes the tag without its v prefix)",
    )
    return parser.parse_args()


def _read_artifact(path: Path) -> Artifact:
    members: dict[str, int] = {}
    text: dict[str, str] = {}
    if path.suffix == ".whl":
        # Wheels are ZIP archives and store paths relative to the archive root.
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                members[item.filename] = item.file_size
                if item.filename.endswith(("/METADATA", "/entry_points.txt")):
                    text[item.filename] = archive.read(item).decode("utf-8")
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, mode="r:gz") as archive:
            files = [item for item in archive.getmembers() if item.isfile()]
            # A conventional sdist has one versioned top-level directory. Drop
            # that prefix so wheel and sdist membership can be checked alike.
            roots = {PurePosixPath(item.name).parts[0] for item in files}
            if len(roots) != 1:
                raise ValueError(f"{path.name}: sdist must have exactly one root directory")
            root = next(iter(roots))
            for item in files:
                relative = PurePosixPath(*PurePosixPath(item.name).parts[1:]).as_posix()
                members[relative] = item.size
                if relative == "tools/visualize_smpl.ipynb":
                    stream = archive.extractfile(item)
                    if stream is None:
                        raise ValueError(f"{path.name}: cannot read {relative}")
                    text[relative] = stream.read().decode("utf-8")
    else:
        raise ValueError(f"unsupported artifact type: {path}")
    return Artifact(path=path, members=members, text=text)


def _assert_safe(artifact: Artifact, max_artifact_bytes: int) -> None:
    # The size ceiling catches accidental binary inclusion even if a new file
    # type has not yet been added to FORBIDDEN_SUFFIXES.
    if artifact.path.stat().st_size > max_artifact_bytes:
        raise ValueError(
            f"{artifact.path.name}: artifact is {artifact.path.stat().st_size} bytes; "
            f"limit is {max_artifact_bytes}"
        )
    forbidden: list[str] = []
    for name in artifact.members:
        path = PurePosixPath(name)
        parts = set(path.parts)
        # Generated result directories historically use several outputs*
        # names, so check the prefix in addition to the exact deny-list.
        if parts & FORBIDDEN_DIRECTORY_NAMES:
            forbidden.append(name)
        elif any(part.startswith("outputs") for part in path.parts):
            forbidden.append(name)
        elif path.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden.append(name)
    if forbidden:
        preview = ", ".join(sorted(forbidden)[:10])
        raise ValueError(f"{artifact.path.name}: forbidden release files: {preview}")


def _require_members(artifact: Artifact, required: set[str]) -> None:
    missing = sorted(required - set(artifact.members))
    if missing:
        raise ValueError(f"{artifact.path.name}: missing required files: {', '.join(missing)}")


def _check_wheel(artifact: Artifact, require_license: bool, version: str) -> None:
    # This set represents the minimum installed runtime surface, including the
    # package-data profiles that are easy to omit from a wheel accidentally.
    required = {
        "sparse2smpl/__init__.py",
        "sparse2smpl/amass_io.py",
        "sparse2smpl/bundle.py",
        "sparse2smpl/py.typed",
        "sparse2smpl/resources.py",
        "sparse2smpl/avi_compare.py",
        "sparse2smpl/visualize.py",
        *(f"sparse2smpl/profile_data/{name}.yaml" for name in BUILTIN_PROFILES),
    }
    _require_members(artifact, required)
    leaked_tools = sorted(
        name for name in artifact.members if PurePosixPath(name).parts[0] == "tools"
    )
    if leaked_tools:
        raise ValueError(
            f"{artifact.path.name}: generic top-level tools package leaked into wheel"
        )
    metadata = next((value for name, value in artifact.text.items() if name.endswith("/METADATA")), "")
    entry_points = next(
        (value for name, value in artifact.text.items() if name.endswith("/entry_points.txt")), ""
    )
    # Validate the rendered core metadata rather than trusting pyproject.toml;
    # build backends can normalize or omit fields during packaging.
    for header in (
        "Name: sparse-smpl-fit",
        f"Version: {version}",
        "Requires-Python: >=3.10",
        "Project-URL: Homepage, https://github.com/wisermaclab/SparseSMPLFit",
        "Project-URL: Repository, https://github.com/wisermaclab/SparseSMPLFit",
        "Project-URL: Issues, https://github.com/wisermaclab/SparseSMPLFit/issues",
    ):
        if header not in metadata:
            raise ValueError(f"{artifact.path.name}: metadata is missing {header!r}")
    # Both public commands must survive the build-backend translation into the
    # wheel's entry_points.txt.
    for entry_point in (
        "sparse-smpl-fit = sparse2smpl.cli:main",
        "visualize-smpl = sparse2smpl.visualize:main",
    ):
        if entry_point not in entry_points:
            raise ValueError(f"{artifact.path.name}: missing console script {entry_point!r}")
    if require_license and not any(
        PurePosixPath(name).name in LICENSE_NAMES for name in artifact.members
    ):
        raise ValueError(f"{artifact.path.name}: release requires a bundled code license")
    if require_license and "License-Expression:" not in metadata:
        raise ValueError(f"{artifact.path.name}: metadata requires an SPDX License-Expression")


def _check_sdist(artifact: Artifact, require_license: bool) -> None:
    # The sdist intentionally carries contributor tests and release documents,
    # while the wheel contains only importable runtime code and package data.
    required = {
        "BUNDLE_PREPARATION.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "HOWTO_NEW_DATASET.md",
        "LICENSE",
        "MANIFEST.in",
        "README.md",
        "RELEASING.md",
        "SECURITY.md",
        "THIRD_PARTY_ASSETS.md",
        "pyproject.toml",
        "scripts/check_distribution.py",
        "scripts/smoke_installed.py",
        "sparse2smpl/avi_compare.py",
        "sparse2smpl/visualize.py",
        "tests/test_amass_visualizer.py",
        "tests/test_bundle.py",
        "tests/test_resources.py",
        "tools/smpl_avi_compare.py",
        "tools/visualize_smpl.ipynb",
        "tools/visualize_smpl.py",
        *(f"profiles/{name}.yaml" for name in BUILTIN_PROFILES),
        *(f"sparse2smpl/profile_data/{name}.yaml" for name in BUILTIN_PROFILES),
    }
    _require_members(artifact, required)
    notebook_name = "tools/visualize_smpl.ipynb"
    try:
        notebook = json.loads(artifact.text[notebook_name])
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{artifact.path.name}: {notebook_name} must be valid JSON"
        ) from exc
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("execution_count") is not None or cell.get("outputs"):
            raise ValueError(
                f"{artifact.path.name}: {notebook_name} cell {index} contains "
                "saved execution state"
            )
    notebook_text = artifact.text[notebook_name]
    private_path_patterns = (r"/Users/[^/]+/", r"/home/[^/]+/", r"[A-Za-z]:\\Users\\")
    if any(re.search(pattern, notebook_text) for pattern in private_path_patterns):
        raise ValueError(
            f"{artifact.path.name}: {notebook_name} contains a developer-home path"
        )
    if require_license and not any(name in artifact.members for name in LICENSE_NAMES):
        raise ValueError(f"{artifact.path.name}: release requires a bundled code license")


def check_distribution(
    dist_dir: Path,
    *,
    require_license: bool = False,
    max_artifact_bytes: int = 10_000_000,
    expected_version: str | None = None,
) -> tuple[Path, Path]:
    """Validate the sole wheel and sdist in a release directory.

    Args:
        dist_dir: Directory containing exactly one wheel and one ``.tar.gz``.
        require_license: Require a root license, bundled license files, and an
            SPDX license expression in wheel metadata.
        max_artifact_bytes: Maximum permitted size of either artifact.
        expected_version: Optional release-tag version to compare with source
            metadata and artifact filenames.

    Returns:
        Paths to the validated wheel and source distribution.

    Raises:
        ValueError: If artifacts are missing, stale, unsafe, oversized,
            incomplete, inconsistently versioned, or contain forbidden assets.
    """

    # Requiring exactly one artifact of each kind prevents stale files in dist/
    # from being mistaken for the release currently under review.
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError(
            f"{dist_dir}: expected exactly one wheel and one .tar.gz sdist; "
            f"found {len(wheels)} wheel(s) and {len(sdists)} sdist(s)"
        )
    if require_license and not any(Path(name).is_file() for name in LICENSE_NAMES):
        raise ValueError("release requires a root LICENSE, LICENSE.txt, or LICENSE.md")
    # The project metadata, import-time version, optional release tag, and both
    # filenames must all identify the same release.
    with Path("pyproject.toml").open("rb") as stream:
        version = str(tomllib.load(stream)["project"]["version"])
    init_text = Path("sparse2smpl/__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_text, re.MULTILINE)
    if match is None or match.group(1) != version:
        actual = None if match is None else match.group(1)
        raise ValueError(f"version mismatch: pyproject.toml={version!r}, sparse2smpl={actual!r}")
    if expected_version is not None and expected_version != version:
        raise ValueError(f"release tag version {expected_version!r} does not match project {version!r}")
    normalized = version.replace("-", "_")
    if normalized not in wheels[0].name or normalized not in sdists[0].name:
        raise ValueError(f"artifact filenames do not contain project version {version!r}")
    wheel = _read_artifact(wheels[0])
    sdist = _read_artifact(sdists[0])
    # Apply leakage and size checks uniformly before artifact-specific checks.
    for artifact in (wheel, sdist):
        _assert_safe(artifact, max_artifact_bytes)
    _check_wheel(wheel, require_license, version)
    _check_sdist(sdist, require_license)
    return wheel.path, sdist.path


def main() -> int:
    """Run distribution validation from command-line arguments."""

    args = _parse_args()
    try:
        wheel, sdist = check_distribution(
            args.dist_dir,
            require_license=args.require_license,
            max_artifact_bytes=args.max_artifact_bytes,
            expected_version=args.expected_version,
        )
    except ValueError as error:
        raise SystemExit(f"release artifact check failed: {error}") from error
    print(f"validated wheel: {wheel}")
    print(f"validated sdist: {sdist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
