# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Resolve separately reviewed C3D marker-to-SMPL surface attachments."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import yaml

from .profile import MarkerShapeRefinement


class MarkerLayoutUnavailable(RuntimeError):
    """Raised when an optional external marker attachment layout is absent."""


def resolve_marker_vertices(
    settings: MarkerShapeRefinement,
) -> tuple[dict[str, int], str]:
    """Resolve marker vertex IDs without bundling separately licensed data."""

    if settings.marker_vertices:
        return dict(settings.marker_vertices), "profile:inline"
    if settings.layout_path is not None:
        return _load_layout_file(settings.layout_path), str(settings.layout_path)
    if settings.layout_provider == "moshpp":
        return _load_moshpp_layout()
    raise MarkerLayoutUnavailable("no marker attachment layout is configured")


def _load_layout_file(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise MarkerLayoutUnavailable(f"marker attachment layout does not exist: {path}")
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"marker attachment layout {path} must contain a mapping")
    model_type = str(payload.get("model_type", "smpl")).lower()
    if model_type != "smpl":
        raise ValueError(
            f"marker attachment layout {path} targets {model_type!r}, not base SMPL"
        )
    values = payload.get("marker_vertices", payload.get("vertices", payload))
    if not isinstance(values, dict):
        raise ValueError(f"marker attachment layout {path} has no marker_vertices mapping")
    return _validate_layout(values, str(path))


def _load_moshpp_layout() -> tuple[dict[str, int], str]:
    """Read a local or installed MoSh++ mapping without importing its runtime."""

    local_candidates = (
        Path("models/moshpp/marker_vids.py"),
        Path("models/moshpp/src/moshpp/marker_layout/marker_vids.py"),
    )
    for source_path in local_candidates:
        if source_path.is_file():
            return _load_moshpp_source(source_path)

    try:
        spec = importlib.util.find_spec("moshpp")
    except (ImportError, AttributeError, ValueError) as exc:
        raise MarkerLayoutUnavailable(
            "no local models/moshpp marker layout or installed MoSh++ package was found"
        ) from exc
    if spec is None or spec.origin is None:
        raise MarkerLayoutUnavailable(
            "no local models/moshpp marker layout or installed MoSh++ package was found"
        )
    source_path = Path(spec.origin).parent / "marker_layout" / "marker_vids.py"
    if not source_path.is_file():
        raise MarkerLayoutUnavailable(
            f"installed MoSh++ has no marker layout source at {source_path}"
        )
    return _load_moshpp_source(source_path)


def _load_moshpp_source(source_path: Path) -> tuple[dict[str, int], str]:
    """Extract the static base-SMPL dictionary from one MoSh++ source file."""

    try:
        tree = ast.parse(source_path.read_text(), filename=str(source_path))
    except (OSError, SyntaxError) as exc:
        raise MarkerLayoutUnavailable(
            f"could not read installed MoSh++ marker layout: {exc}"
        ) from exc
    payload = None
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == "all_marker_vids" for target in targets):
            try:
                payload = ast.literal_eval(node.value)
            except (TypeError, ValueError, SyntaxError) as exc:
                raise MarkerLayoutUnavailable(
                    "installed MoSh++ marker layout is not a static mapping"
                ) from exc
            break
    if not isinstance(payload, dict) or not isinstance(payload.get("smpl"), dict):
        raise MarkerLayoutUnavailable(
            "installed MoSh++ marker layout contains no base-SMPL mapping"
        )
    return _validate_layout(payload["smpl"], str(source_path)), f"moshpp:{source_path}"


def _validate_layout(values: dict, source: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for raw_name, raw_index in values.items():
        name = str(raw_name).strip()
        try:
            index = int(raw_index)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"marker attachment {name!r} in {source} is not an integer vertex"
            ) from exc
        if not name or index < 0:
            raise ValueError(
                f"marker attachments in {source} need non-empty names and "
                "non-negative vertices"
            )
        result[name] = index
    if not result:
        raise ValueError(f"marker attachment layout {source} is empty")
    return result
