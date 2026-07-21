# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Command line interface for early SparseSMPLFit utilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import yaml

from . import __version__
from .progress import ProgressBar
from .resources import (
    BUILTIN_PROFILE_HELP,
    BUILTIN_PROFILE_NAMES,
    resolve_profile_path,
)
from .runtime import discover_device

DEFAULT_VPOSER_CHECKPOINT = Path("models/vposer_v1_0/snapshots/TR00_E096.pt")


def build_parser() -> argparse.ArgumentParser:
    """Build the complete ``sparse-smpl-fit`` command-line parser."""

    parser = argparse.ArgumentParser(
        prog="sparse-smpl-fit",
        description="Fit base-SMPL shape and pose from sparse 3D skeleton observations.",
        epilog=(
            f"Built-in profiles: {', '.join(BUILTIN_PROFILE_NAMES)}. "
            "Custom YAML profile paths are also supported."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser(
        "inspect",
        help="inspect datasets, frames, models, source motion, or converted NPZ files",
    )
    inspect_subparsers = inspect.add_subparsers(dest="inspect_kind", required=True)

    validate = inspect_subparsers.add_parser(
        "amass",
        help="validate and summarize a timed AMASS-style base-SMPL NPZ archive",
    )
    validate.add_argument("input", type=Path)
    validate.set_defaults(operation="validate-amass")

    bundle_frame = inspect_subparsers.add_parser(
        "bundle-frame",
        help="resolve one requested parent frame to an accepted output segment",
    )
    bundle_frame.add_argument("manifest", type=Path)
    bundle_frame_query = bundle_frame.add_mutually_exclusive_group(required=True)
    bundle_frame_query.add_argument("--frame-id")
    bundle_frame_query.add_argument("--source-frame-id")
    bundle_frame_query.add_argument("--dataset-index", type=_nonnegative_int)
    bundle_frame_query.add_argument("--selected-index", type=_nonnegative_int)
    bundle_frame.set_defaults(operation="resolve-bundle-frame")

    generic_summary = inspect_subparsers.add_parser(
        "dataset",
        help="summarize a profile-driven skeleton dataset",
    )
    generic_summary.add_argument("input", type=Path)
    generic_summary.add_argument(
        "--profile",
        type=resolve_profile_path,
        required=True,
        help=BUILTIN_PROFILE_HELP,
    )
    generic_summary.set_defaults(operation="summary")

    frame = inspect_subparsers.add_parser(
        "frame",
        help="inspect root initialization for one dataset frame",
    )
    frame.add_argument("input", type=Path)
    frame.add_argument(
        "--profile",
        type=resolve_profile_path,
        required=True,
        help=BUILTIN_PROFILE_HELP,
    )
    frame.add_argument("--sequence", required=True)
    frame.add_argument("--frame", required=True)
    frame.set_defaults(operation="inspect-frame")

    models = inspect_subparsers.add_parser(
        "models",
        help="summarize local SMPL/VPoser model files",
    )
    models.add_argument("models_dir", type=Path, nargs="?", default=Path("models"))
    models.set_defaults(operation="model-summary")

    from .cmu.cli import add_source_arguments

    source_inspect = inspect_subparsers.add_parser(
        "source",
        help="inspect direct-retarget source motion and synchronization metadata",
    )
    add_source_arguments(source_inspect, require_motion=True)
    source_inspect.set_defaults(operation="source-inspect")

    profile = subparsers.add_parser(
        "profile",
        help="create a YAML profile that describes a source dataset or format",
    )
    profile.add_argument(
        "skeleton",
        type=Path,
        help="source skeleton definition, currently BVH hierarchy",
    )
    profile.add_argument("--format", choices=["bvh"], default="bvh", dest="source_format")
    profile.add_argument("--name", help="profile name; defaults to the skeleton filename stem")
    profile.add_argument("--loader", default="npy_sequence", help="dataset.loader value to place in the starter YAML")
    profile.add_argument("--output", type=Path, help="write YAML to this path instead of stdout")
    profile.set_defaults(operation="generate-profile")

    fit = subparsers.add_parser(
        "fit",
        help="estimate reusable subject-specific SMPL shape coefficients",
    )
    fit.add_argument("input", type=Path)
    fit.add_argument(
        "--profile",
        type=resolve_profile_path,
        required=True,
        help=BUILTIN_PROFILE_HELP,
    )
    fit.add_argument("--subject")
    fit.add_argument("--model-root", type=Path, default=Path("models/smpl_models"))
    fit.add_argument("--output-dir", type=Path, default=Path("subject_shapes"))
    fit.add_argument("--iterations", type=_positive_int)
    fit.add_argument("--gender", choices=["neutral", "male", "female"])
    fit.set_defaults(operation="fit-shape")

    convert = subparsers.add_parser(
        "convert",
        help="convert profile-selected joint rotations or positions to SMPL motion",
    )
    convert.add_argument("input", type=Path)
    convert.add_argument(
        "--profile",
        type=resolve_profile_path,
        required=True,
        help=BUILTIN_PROFILE_HELP,
    )
    convert.add_argument("--sequence")
    convert.add_argument("--skeleton", type=Path)
    convert.add_argument("--sync-metadata", type=Path)
    shape_source = convert.add_mutually_exclusive_group()
    shape_source.add_argument("--shape", type=Path)
    shape_source.add_argument(
        "--gender",
        choices=["neutral", "male", "female"],
        help=(
            "SMPL gender to use when fitting a new shape; synchronized C3D "
            "markers do not infer it"
        ),
    )
    convert.add_argument("--model-root", type=Path, default=Path("models/smpl_models"))
    convert.add_argument("--vposer-checkpoint", type=Path)
    convert.add_argument("--output-dir", type=Path, default=Path("outputs"))
    convert.add_argument("--shape-output", type=Path)
    convert.add_argument("--shape-iterations", type=_positive_int)
    convert.add_argument("--pose-iterations", type=_positive_int)
    convert.add_argument("--max-frames", type=_positive_int)
    convert.add_argument("--no-diagnostics", action="store_true")
    convert.set_defaults(operation="convert")

    mesh = subparsers.add_parser(
        "visualize",
        help="render a mesh preview from any AMASS-compatible SMPL motion",
    )
    mesh.add_argument("fit_npz", type=Path)
    mesh.add_argument("--model-root", type=Path, default=Path("models/smpl_models"))
    mesh.add_argument("--output-dir", type=Path)
    mesh.set_defaults(operation="visualize-mesh")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a SparseSMPLFit CLI command and return its process exit status."""

    parser = build_parser()
    args = parser.parse_args(argv)
    operation = args.operation
    progress = ProgressBar() if operation in {"fit-shape", "convert"} else None
    args.progress = progress

    # Shape fitting and motion conversion share user-facing commands. The
    # selected profile decides whether the input follows a positional loader or
    # a direct joint-rotation retargeting pipeline.
    if operation == "fit-shape" and _is_source_retarget_profile(args.profile):
        if args.gender is None:
            parser.error("direct-retarget shape fitting requires --gender")
        if args.subject is not None:
            parser.error("--subject applies only to positional shape fitting")
        args.operation = operation = "source-fit-shape"
        args.skeleton = args.input
        args.iterations = args.iterations or 300
        args.output = args.output_dir / f"{args.input.stem}_shape.npz"

    if operation == "convert":
        if _is_source_retarget_profile(args.profile):
            if args.skeleton is None:
                parser.error(
                    "direct-retarget conversion requires --skeleton until source-file "
                    "discovery is added"
                )
            if args.shape is None and args.gender is None:
                parser.error(
                    "direct-retarget conversion requires --shape or --gender"
                )
            incompatible = [
                option
                for option, supplied in (
                    ("--sequence", args.sequence is not None),
                    ("--vposer-checkpoint", args.vposer_checkpoint is not None),
                    ("--pose-iterations", args.pose_iterations is not None),
                    ("--max-frames", args.max_frames is not None),
                    ("--no-diagnostics", args.no_diagnostics),
                )
                if supplied
            ]
            if incompatible:
                parser.error(
                    "direct-retarget conversion does not use "
                    + ", ".join(incompatible)
                )
            args.operation = operation = "source-convert"
            args.motion = args.input
            args.output = args.output_dir
            args.shape_iterations = args.shape_iterations or 300
        else:
            incompatible = [
                option
                for option, supplied in (
                    ("--skeleton", args.skeleton is not None),
                    ("--sync-metadata", args.sync_metadata is not None),
                    ("--shape-output", args.shape_output is not None),
                )
                if supplied
            ]
            if incompatible:
                parser.error(
                    "positional conversion does not use " + ", ".join(incompatible)
                )
            args.vposer_checkpoint = (
                args.vposer_checkpoint or DEFAULT_VPOSER_CHECKPOINT
            )
            if args.sequence is None:
                _, dataset = _load_profile_dataset(args.profile, args.input)
                args.sequence = _first_sequence_id(dataset)
            args.operation = operation = "fit-sequence"

    from .cmu.cli import SOURCE_OPERATIONS

    if operation in SOURCE_OPERATIONS:
        from .cmu.cli import run_source_command

        return run_source_command(args)
    if operation == "validate-amass":
        from .amass_io import validate_amass_smpl

        summary = validate_amass_smpl(args.input)
        summary["input"] = str(args.input)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if operation == "resolve-bundle-frame":
        from .bundle import (
            BundleFrameNotFoundError,
            RejectedBundleFrameError,
            resolve_bundle_frame,
        )

        try:
            location = resolve_bundle_frame(
                args.manifest,
                frame_id=args.frame_id,
                source_frame_id=args.source_frame_id,
                dataset_index=args.dataset_index,
                selected_index=args.selected_index,
            )
        except RejectedBundleFrameError as exc:
            print(json.dumps(exc.as_dict(), indent=2, sort_keys=True), file=sys.stderr)
            return 2
        except BundleFrameNotFoundError as exc:
            print(json.dumps(exc.as_dict(), indent=2, sort_keys=True), file=sys.stderr)
            return 3
        print(json.dumps(location.as_dict(), indent=2, sort_keys=True))
        return 0
    if operation == "summary":
        profile, dataset = _load_profile_dataset(args.profile, args.input)
        payload = {
            "profile": profile.name,
            "input": str(args.input),
            "fit_defaults": {
                "shape_iterations": profile.fit_defaults.shape_iterations,
                "pose_iterations": profile.fit_defaults.pose_iterations,
                "pose_weights": profile.fit_defaults.pose_weights,
            },
            "robust_fitting": {
                "isolated_target_weight": profile.robust_fitting.isolated_target_weight,
                "max_downweighted_run": profile.robust_fitting.max_downweighted_run,
                "temporal_gap_factor": profile.robust_fitting.temporal_gap_factor,
            },
            "pose_analysis": {
                "enabled": profile.pose_analysis.enabled,
                "side_swap_detection": profile.pose_analysis.side_swap_detection,
                "side_swap_vposer_energy_margin": (
                    profile.pose_analysis.side_swap_vposer_energy_margin
                ),
            },
            "source_joint_names": list(profile.joint_names),
            "target_joint_names": list(profile.target_names),
            "sequences": dataset.summary(),
            "subject_groups": {key: list(value) for key, value in dataset.subject_groups().items()},
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if operation == "inspect-frame":
        from .geometry import yaw_from_facing
        from .profiles import evaluate_source_targets, root_frame_from_targets

        profile, dataset = _load_profile_dataset(args.profile, args.input)
        frame = dataset.get_frame(args.sequence, args.frame)
        # Report the same transformed targets and root initialization consumed
        # by fitting, making this command useful for profile review.
        target = evaluate_source_targets(profile, frame.source_joints)
        root_frame = root_frame_from_targets(profile, target)
        pelvis_idx = profile.target_index[profile.root_initialization.pelvis]
        payload = {
            "profile": profile.name,
            "sequence_id": frame.sequence_id,
            "frame_id": frame.frame_id,
            "subject_id": frame.subject_id,
            "metadata": frame.metadata,
            "pelvis_smpl": target[pelvis_idx].tolist(),
            "facing_smpl": root_frame[:, 2].tolist(),
            "root_yaw_radians": yaw_from_facing(root_frame[:, 2]),
        }
        if frame.source_frame_id is not None:
            payload["source_frame_id"] = frame.source_frame_id
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if operation == "model-summary":
        from .models import discover_vposer_checkpoints, smpl_model_candidates

        vposer = discover_vposer_checkpoints(args.models_dir)
        smpl = smpl_model_candidates(args.models_dir)
        payload = {
            "vposer_checkpoints": [
                {"version": checkpoint.version, "path": str(checkpoint.path)} for checkpoint in vposer
            ],
            "smpl_model_candidates": [str(path) for path in smpl],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if operation == "generate-profile":
        from .profile_template import load_skeleton_definition, render_profile_template

        # Template generation extracts topology only; the emitted TODO markers
        # require a human to review semantic joint mappings before fitting.
        skeleton = load_skeleton_definition(args.skeleton, source_format=args.source_format)
        profile_name = args.name or _profile_name_from_path(args.skeleton)
        text = render_profile_template(skeleton, name=profile_name, dataset_loader=args.loader)
        if args.output is None:
            print(text, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text)
            payload = {
                "output_path": str(args.output),
                "profile": profile_name,
                "joints": len(skeleton.joints),
                "source_edges": len(skeleton.edges),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if operation == "fit-shape":
        from .profile_fit import fit_profile_shape
        from .shape_fit import save_shape_result

        device = discover_device()
        progress("load input", 0, 1, None)
        profile, dataset = _load_profile_dataset(args.profile, args.input)
        progress("load input", 1, 1, None)
        subject, sequence_ids = _subject_sequence_ids(dataset, args.subject)
        result = fit_profile_shape(
            dataset,
            sequence_ids,
            model_root=args.model_root,
            genders=(args.gender,) if args.gender is not None else ("neutral", "male", "female"),
            iterations=_shape_iterations(args, profile),
            device=device,
            progress=progress,
        )
        output_path = args.output_dir / f"{subject}_shape.npz"
        save_shape_result(result, output_path)
        payload = {
            "output_path": str(output_path),
            "profile": profile.name,
            "subject": subject,
            "sequences": result.source_sequences,
            "gender": result.gender,
            "betas": result.betas.tolist(),
            "fit_metrics": result.fit_metrics,
            "device": device,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if operation == "fit-sequence":
        from .profile_fit import fit_profile_sequence_segments

        device = discover_device()
        progress("load input", 0, 1, None)
        profile, dataset = _load_profile_dataset(args.profile, args.input)
        progress("load input", 1, 1, None)
        sequence_id = args.sequence
        shape_result, segmented = fit_profile_sequence_segments(
            profile,
            dataset,
            sequence_id,
            model_root=args.model_root,
            vposer_checkpoint=args.vposer_checkpoint,
            output_dir=args.output_dir,
            shape_path=args.shape,
            genders=(args.gender,) if args.gender is not None else ("neutral", "male", "female"),
            shape_iterations=args.shape_iterations,
            pose_iterations=args.pose_iterations,
            max_frames=args.max_frames,
            device=device,
            progress=progress,
        )
        diagnostic_records = []
        if not args.no_diagnostics:
            from .diagnostics import write_pose_diagnostics

            for segment in segmented.segments:
                paths = write_pose_diagnostics(
                    segment.result,
                    segment.output_path.parent / "diagnostics",
                    model_root=args.model_root,
                    profile=profile,
                )
                diagnostic_records.append(
                    {
                        "segment_index": segment.segment_index,
                        "paths": [str(path) for path in paths],
                    }
                )
        only_output = (
            str(segmented.segments[0].output_path)
            if len(segmented.segments) == 1
            else None
        )
        payload = {
            "output_path": only_output,
            "output_paths": [
                str(segment.output_path) for segment in segmented.segments
            ],
            "manifest": str(segmented.manifest_path),
            "diagnostics": diagnostic_records,
            "profile": profile.name,
            "sequence": sequence_id,
            "subject": (
                segmented.segments[0].result.subject_id
                if segmented.segments
                else None
            ),
            "shape_gender": shape_result.gender,
            "shape_sequences": shape_result.source_sequences,
            "device": device,
            "input_frames": segmented.input_frame_count,
            "output_frames": int(
                sum(len(segment.result.frame_ids) for segment in segmented.segments)
            ),
            "segments": [
                {
                    "segment_index": segment.segment_index,
                    "output_path": str(segment.output_path),
                    "frames": int(len(segment.result.frame_ids)),
                }
                for segment in segmented.segments
            ],
            "rejected_frames": [
                {
                    "selected_index": item.selected_index,
                    "dataset_index": item.dataset_index,
                    "frame_id": item.frame_id,
                    "source_frame_id": item.source_frame_id,
                    "reason": item.reason,
                }
                for item in segmented.rejected_frames
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if operation == "visualize-mesh":
        from .visualize import load_amass_sequence, render_smpl_surface

        sequence = load_amass_sequence(args.fit_npz)
        output_dir = (
            args.output_dir
            if args.output_dir is not None
            else args.fit_npz.parent / "diagnostics"
        )
        preview_path = output_dir / "mesh_preview.png"
        frame_indices = np.arange(sequence.frame_count, dtype=np.int64)
        preview = render_smpl_surface(
            sequence,
            frame_indices,
            preview_path,
            model_root=args.model_root,
            device=discover_device(),
            show_joints=True,
        )
        payload = {
            "fit_npz": str(args.fit_npz),
            "mesh_preview": str(preview.output_path),
            "frames": sequence.frame_count,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    raise AssertionError(f"unhandled operation {operation}")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    """Parse a zero-based CLI index."""

    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _shape_iterations(args: argparse.Namespace, profile) -> int:
    return args.iterations if args.iterations is not None else profile.fit_defaults.shape_iterations


def _load_profile_dataset(profile_path: Path, input_path: Path):
    # Centralizing this pair keeps every CLI command on the same profile parsing
    # and loader-dispatch path.
    from .profiles import load_profile
    from .skeleton_data import SkeletonDataset

    profile = load_profile(profile_path)
    return profile, SkeletonDataset.load(profile, input_path)


def _is_source_retarget_profile(profile_path: Path) -> bool:
    """Return whether a profile selects a direct joint-rotation pipeline."""

    payload = yaml.safe_load(profile_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"profile {profile_path} must contain a YAML mapping")
    has_source = isinstance(payload.get("source"), dict)
    has_dataset = isinstance(payload.get("dataset"), dict)
    if has_source == has_dataset:
        raise ValueError(
            f"profile {profile_path} must declare exactly one of source or dataset"
        )
    return has_source


def _profile_name_from_path(path: Path) -> str:
    name = re.sub(r"[^0-9A-Za-z]+", "_", path.stem).strip("_").lower()
    return name or "skeleton_profile"


def _first_sequence_id(dataset) -> str:
    sequence_ids = dataset.sequence_ids()
    if not sequence_ids:
        raise ValueError("dataset has no sequences")
    if len(sequence_ids) != 1:
        raise ValueError(
            f"dataset has {len(sequence_ids)} sequences; select one explicitly: {sequence_ids}"
        )
    return sequence_ids[0]


def _subject_sequence_ids(dataset, requested_subject: str | None) -> tuple[str, tuple[str, ...]]:
    groups = dataset.subject_groups()
    # Never choose silently among several subjects: shape is subject-level and a
    # mistaken group would contaminate every downstream sequence fit.
    if requested_subject is None:
        if not groups:
            raise ValueError("dataset has no subject groups")
        if len(groups) != 1:
            raise ValueError(
                f"dataset has {len(groups)} subjects; pass --subject from: {sorted(groups)}"
            )
        subject = next(iter(groups))
        return subject, groups[subject]
    if requested_subject in groups:
        return requested_subject, groups[requested_subject]
    raise ValueError(f"unknown subject {requested_subject!r}; available subjects: {sorted(groups)}")


if __name__ == "__main__":
    raise SystemExit(main())
