# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""CLI wiring for profile-selected source inspection and direct retargeting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import __version__
from ..amass_io import (
    AMASS_WORLD_FORWARD_AXIS,
    AMASS_WORLD_UP_AXIS,
    validate_amass_smpl,
    write_amass_smpl,
)
from ..pose_fit import load_shape_npz
from ..resources import BUILTIN_PROFILE_HELP, resolve_profile_path
from ..runtime import discover_device
from ..shape_fit import save_shape_result
from .amc import parse_amc
from .asf import parse_asf
from .c3d import read_c3d_trajectories, validate_c3d_sync
from .profile import SMPL_JOINT_NAMES, load_source_retarget_profile
from .retarget import retarget_to_smpl
from .shape import fit_shape_from_asf, refine_shape_from_c3d


SOURCE_OPERATIONS = ("source-inspect", "source-fit-shape", "source-convert")
SMPL_WORLD_UP_AXIS = "y"
SMPL_WORLD_FORWARD_AXIS = "z"


def add_source_arguments(parser, *, require_motion: bool) -> None:
    """Add direct-retarget source paths to an enclosing command parser."""

    parser.add_argument("--skeleton", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=require_motion)
    parser.add_argument("--sync-metadata", type=Path)
    parser.add_argument(
        "--profile",
        type=resolve_profile_path,
        required=True,
        help=BUILTIN_PROFILE_HELP,
    )


def run_source_command(args: argparse.Namespace) -> int:
    """Execute a profile-selected source command and return its exit status."""

    operation = args.operation
    progress = args.progress
    if operation == "source-convert":
        progress("direct conversion", 0, 4, "loading source")
    # Parse the profile before any source file because it selects the pipeline,
    # physical-unit conversion, coordinate frame, and reviewed joint mappings.
    profile = load_source_retarget_profile(args.profile)
    skeleton = parse_asf(args.skeleton, profile)

    if operation == "source-fit-shape":
        device = discover_device()
        result = fit_shape_from_asf(
            skeleton,
            profile,
            gender=args.gender,
            model_root=args.model_root,
            iterations=args.iterations,
            device=device,
            progress=progress,
        )
        save_shape_result(result, args.output)
        print(
            json.dumps(
                {
                    "output_path": str(args.output),
                    "subject": args.skeleton.stem,
                    "gender": result.gender,
                    "betas": result.betas.tolist(),
                    "fit_metrics": result.fit_metrics,
                    "device": device,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    motion = parse_amc(args.motion, skeleton)
    # Load labels/trajectories as well as timing. The profile decides whether
    # marker observations participate in a newly fitted shape.
    c3d_trajectories = (
        read_c3d_trajectories(args.sync_metadata)
        if args.sync_metadata is not None
        else None
    )
    c3d = None if c3d_trajectories is None else c3d_trajectories.metadata
    if c3d is not None:
        validate_c3d_sync(c3d, motion.frame_ids)

    if operation == "source-convert":
        progress("direct conversion", 1, 4, "source loaded")

    if operation == "source-inspect":
        mapped_targets = {mapping.smpl_joint for mapping in profile.joint_mappings}
        mapped_sources = {
            source for mapping in profile.joint_mappings for source in mapping.source_joints
        }
        source_with_motion = {"root", *(bone.name for bone in skeleton.bones if bone.dof)}
        payload = {
            "profile": profile.name,
            "source_dataset": profile.source_dataset,
            "source_pipeline": profile.source_pipeline,
            "pose_analysis": {
                "enabled": profile.pose_analysis.enabled,
                "side_swap_detection": profile.pose_analysis.side_swap_detection,
            },
            "coordinate_transform": {
                "axes": list(profile.coordinate_transform.axes),
                "signs": list(profile.coordinate_transform.signs),
            },
            "marker_shape_refinement": {
                "enabled": profile.marker_shape_refinement.enabled,
                "layout_provider": profile.marker_shape_refinement.layout_provider,
                "layout_file": (
                    None
                    if profile.marker_shape_refinement.layout_path is None
                    else str(profile.marker_shape_refinement.layout_path)
                ),
                "missing_layout": profile.marker_shape_refinement.missing_layout,
                "coordinate_transform": {
                    "axes": list(
                        profile.marker_shape_refinement.coordinate_transform.axes
                    ),
                    "signs": list(
                        profile.marker_shape_refinement.coordinate_transform.signs
                    ),
                },
            },
            "retarget_world": {
                "up_axis": SMPL_WORLD_UP_AXIS,
                "forward_axis": SMPL_WORLD_FORWARD_AXIS,
            },
            "serialized_world": {
                "up_axis": AMASS_WORLD_UP_AXIS,
                "forward_axis": AMASS_WORLD_FORWARD_AXIS,
            },
            "skeleton": str(args.skeleton),
            "motion": str(args.motion),
            "subject": args.skeleton.stem,
            "sequence": _sequence_name(args.motion),
            "units": {
                "asf_length_value": skeleton.length_unit,
                "metres_per_stored_unit": skeleton.length_scale_to_m,
                "internal_length": "metres",
                "source_angle": skeleton.angle_unit,
                "internal_angle": "radians",
            },
            "frames": motion.frame_count,
            "frame_range": [int(motion.frame_ids[0]), int(motion.frame_ids[-1])],
            "bones": len(skeleton.bones),
            "motion_channels": {name: int(values.shape[1]) for name, values in motion.channels.items()},
            "mapping": {
                "mapped_smpl_joints": sorted(mapped_targets),
                "unmapped_smpl_joints": sorted(set(SMPL_JOINT_NAMES) - mapped_targets),
                "unmapped_animated_source_joints": sorted(source_with_motion - mapped_sources),
            },
            "lateral_motion_rules": [
                {
                    "name": rule.name,
                    "mode": rule.mode,
                    "axis": rule.axis,
                    "smpl_joints": list(rule.smpl_joints),
                }
                for rule in profile.lateral_motion_scales
            ],
            "declared_framerate": profile.frame_rate,
            "sync_metadata": None if c3d is None else {
                "path": str(c3d.source_path),
                "markers": c3d.point_count,
                "frames": c3d.frame_count,
                "frame_range": [c3d.first_frame, c3d.last_frame],
                "point_rate": c3d.point_rate,
                "processor": c3d.processor,
                "source_units": c3d_trajectories.source_units,
                "marker_names": list(c3d_trajectories.marker_names),
                "synchronized": True,
            },
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if operation != "source-convert":
        raise AssertionError(f"unhandled profile source operation {operation}")
    device = discover_device()
    output_path = _conversion_output_path(args.output, args.motion)
    # Conversion either consumes a reviewed reusable shape or fits one explicitly
    # for the requested gender; there is no implicit gender/model selection.
    if args.shape is not None:
        betas, gender = load_shape_npz(args.shape)
        shape_method = _shape_method(args.shape)
    else:
        shape_result = fit_shape_from_asf(
            skeleton,
            profile,
            gender=args.gender,
            model_root=args.model_root,
            iterations=args.shape_iterations,
            device=device,
            progress=progress,
        )
        if c3d_trajectories is not None:
            shape_result = refine_shape_from_c3d(
                skeleton,
                motion,
                profile,
                c3d_trajectories,
                shape_result,
                model_root=args.model_root,
                device=device,
                progress=progress,
            )
        betas, gender = shape_result.betas, shape_result.gender
        shape_method = str(shape_result.fit_metrics.get("shape_method", "asf_lengths"))
        if args.shape_output is not None:
            save_shape_result(shape_result, args.shape_output)

    progress("direct conversion", 2, 4, "shape ready")

    frame_rate = _frame_rate(profile.frame_rate, c3d)
    result = retarget_to_smpl(
        skeleton,
        motion,
        profile,
        betas=betas,
        gender=gender,
        model_root=args.model_root,
        device=device,
        progress=progress,
    )
    progress("direct conversion", 3, 4, "motion retargeted")
    source_subject = args.skeleton.stem
    source_sequence = _sequence_name(args.motion)
    # Preserve source identities, retargeting choices, and coordinate axes as
    # pickle-free provenance fields beside the AMASS-style core arrays.
    write_amass_smpl(
        output_path,
        poses=result.poses,
        trans=result.trans,
        betas=betas,
        gender=gender,
        mocap_framerate=frame_rate,
        world_up_axis=SMPL_WORLD_UP_AXIS,
        world_forward_axis=SMPL_WORLD_FORWARD_AXIS,
        root_joint_offset=result.root_joint_offset,
        source_dataset=np.asarray(profile.source_dataset),
        source_pipeline=np.asarray(profile.source_pipeline),
        model_world_up_axis=np.asarray(SMPL_WORLD_UP_AXIS),
        model_world_forward_axis=np.asarray(SMPL_WORLD_FORWARD_AXIS),
        retarget_world_up_axis=np.asarray(SMPL_WORLD_UP_AXIS),
        retarget_world_forward_axis=np.asarray(SMPL_WORLD_FORWARD_AXIS),
        source_subject=np.asarray(source_subject),
        source_sequence=np.asarray(source_sequence),
        source_frame_ids=result.frame_ids,
        source_skeleton=np.asarray(str(args.skeleton)),
        source_motion=np.asarray(str(args.motion)),
        source_sync_metadata=np.asarray(
            str(args.sync_metadata) if args.sync_metadata is not None else ""
        ),
        shape_method=np.asarray(shape_method),
        marker_shape_refinement=np.asarray(
            "not_requested"
            if args.shape is not None or c3d_trajectories is None
            else str(shape_result.fit_metrics.get("marker_refinement_status", "disabled"))
        ),
        retarget_profile=np.asarray(profile.name),
        retarget_method=np.asarray("source_global_rest_aligned"),
        lateral_motion_modes=np.asarray(
            [f"{rule.name}:{rule.mode}" for rule in profile.lateral_motion_scales]
        ),
        fixed_smpl_joints=np.asarray(profile.fixed_smpl_joints),
        distal_pose_policy=np.asarray(
            "smpl_rest_identity" if profile.fixed_smpl_joints else "source_motion"
        ),
        coordinate_transform=profile.source_to_smpl,
        retarget_metrics=np.asarray(json.dumps(result.metrics, sort_keys=True)),
        output_format=np.asarray("amass_style_base_smpl_72"),
        surface_model_type=np.asarray("smpl"),
        sparse_smpl_fit_version=np.asarray(__version__),
        pose_source=np.asarray("direct_profile_source_rotations"),
    )
    summary = validate_amass_smpl(output_path)
    progress("direct conversion", 4, 4, "output written")
    summary.update(
        {
            "output_path": str(output_path),
            "subject": source_subject,
            "sequence": source_sequence,
            "shape_method": shape_method,
            "retarget_metrics": result.metrics,
            "vposer_used": False,
            "device": device,
        }
    )
    if args.shape is None:
        summary["shape_fit_metrics"] = shape_result.fit_metrics
    if args.shape_output is not None and args.shape is None:
        summary["shape_output"] = str(args.shape_output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _frame_rate(profile_rate: float, c3d) -> float:
    """Return the YAML cadence after optional synchronization confirmation."""

    frame_rate = float(profile_rate)
    if not np.isfinite(frame_rate) or frame_rate <= 0.0:
        raise ValueError("profile frame_rate must be positive and finite")
    if c3d is not None and not np.isclose(frame_rate, c3d.point_rate):
        raise ValueError(
            f"profile frame_rate {frame_rate} conflicts with synchronization "
            f"metadata rate {c3d.point_rate}"
        )
    return frame_rate


def _shape_method(path: Path) -> str:
    # Older or externally produced shape files may lack structured fit metrics;
    # classify them conservatively without rejecting an otherwise valid shape.
    with np.load(path, allow_pickle=False) as data:
        if "fit_metrics" not in data:
            return "precomputed_shape"
        try:
            metrics = json.loads(str(np.asarray(data["fit_metrics"]).item()))
        except (TypeError, ValueError, json.JSONDecodeError):
            return "precomputed_shape"
    return str(metrics.get("shape_method", metrics.get("shape_frame_selection", "precomputed_shape")))


def _sequence_name(path: Path) -> str:
    name = path.stem
    return name[:-4] if name.lower().endswith(".amc") else name


def _conversion_output_path(path: Path, motion_path: Path) -> Path:
    """Resolve a source conversion output file from a file or directory path."""

    if path.is_dir():
        return path / f"{_sequence_name(motion_path)}.npz"
    if path.suffix == ".npz":
        return path
    if path.exists() or path.suffix:
        raise ValueError(
            "convert --output-dir must be a directory or a filename ending in .npz"
        )
    return path / f"{_sequence_name(motion_path)}.npz"


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed
