# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Access immutable profiles bundled with the installed distribution."""

from __future__ import annotations

from contextlib import ExitStack
from importlib.resources import as_file, files
from pathlib import Path
import atexit


BUILTIN_PROFILE_NAMES: tuple[str, ...] = ("cmu", "mmradarpose", "rtpose", "smpl")
BUILTIN_PROFILE_HELP = (
    "profile YAML path or built-in name; built-ins: "
    + ", ".join(BUILTIN_PROFILE_NAMES)
)

# ``as_file`` may extract resources from a zipped installation. Keep all such
# contexts alive for the process lifetime because CLI defaults store Paths.
_RESOURCE_STACK = ExitStack()
atexit.register(_RESOURCE_STACK.close)


def builtin_profile_path(name: str) -> Path:
    """Return a usable filesystem path for a bundled YAML profile.

    ``importlib.resources`` may need to extract a resource when a package is
    loaded from a zip file.  The extraction is kept alive until interpreter
    shutdown so the returned path remains valid for CLI defaults and callers.
    """
    normalized = str(name).strip().lower()
    if normalized.endswith(".yaml"):
        normalized = normalized[:-5]
    if normalized not in BUILTIN_PROFILE_NAMES:
        choices = ", ".join(BUILTIN_PROFILE_NAMES)
        raise ValueError(f"unknown built-in profile {name!r}; choose one of: {choices}")
    resource = files("sparse2smpl.profile_data").joinpath(f"{normalized}.yaml")
    if not resource.is_file():
        raise RuntimeError(f"installed distribution is missing built-in profile {normalized!r}")
    return Path(_RESOURCE_STACK.enter_context(as_file(resource)))


def resolve_profile_path(value: str | Path) -> Path:
    """Resolve an existing custom path or a bundled profile name."""

    # An explicit existing path takes precedence over a built-in name, allowing
    # users to maintain a custom profile named, for example, ``rtpose``.
    candidate = Path(value).expanduser()
    if candidate.exists():
        return candidate
    normalized = str(value).strip().lower()
    stem = normalized[:-5] if normalized.endswith(".yaml") else normalized
    # Require a bare filename for shorthand resolution; strings containing
    # directories are returned as intended custom paths even if currently absent.
    if stem in BUILTIN_PROFILE_NAMES and Path(normalized).name == normalized:
        return builtin_profile_path(stem)
    return candidate
