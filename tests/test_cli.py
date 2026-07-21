# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sparse2smpl.amass_io import write_amass_smpl
from sparse2smpl.cli import build_parser, main
from sparse2smpl.cmu.cli import _conversion_output_path
from sparse2smpl.visualize import build_parser as build_visualizer_parser


@pytest.mark.parametrize(
    "arguments",
    [
        [
            "fit",
            "subject.asf",
            "--profile",
            "cmu",
            "--iterations",
            "0",
        ],
        [
            "convert",
            "input.json",
            "--profile",
            "rtpose",
            "--max-frames",
            "-1",
        ],
        [
            "convert",
            "input.json",
            "--profile",
            "rtpose",
            "--shape",
            "shape.npz",
            "--gender",
            "neutral",
        ],
    ],
)
def test_cli_rejects_invalid_numeric_fit_options(arguments):
    with pytest.raises(SystemExit):
        build_parser().parse_args(arguments)


def test_cli_exposes_only_consolidated_top_level_commands():
    parser = build_parser()
    subparsers = next(action for action in parser._actions if getattr(action, "choices", None))
    assert set(subparsers.choices) == {"inspect", "fit", "convert", "visualize", "profile"}


def test_cli_help_lists_built_in_profiles(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["-h"])

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    normalized_help = " ".join(help_text.split())
    assert "Built-in profiles: cmu, mmradarpose, rtpose, smpl." in normalized_help
    assert "Custom YAML profile paths are also supported." in normalized_help

    parser = build_parser()
    subparsers = next(
        action for action in parser._actions if getattr(action, "choices", None)
    )
    normalized_fit_help = " ".join(subparsers.choices["fit"].format_help().split())
    assert "profile YAML path or built-in name" in normalized_fit_help
    assert "cmu, mmradarpose, rtpose, smpl" in normalized_fit_help


def test_profile_and_fit_are_flat_commands():
    profile_args = build_parser().parse_args(["profile", "skeleton.bvh"])
    assert profile_args.operation == "generate-profile"
    assert profile_args.skeleton.name == "skeleton.bvh"

    fit_args = build_parser().parse_args(
        ["fit", "input.npy", "--profile", "rtpose"]
    )
    assert fit_args.operation == "fit-shape"
    assert fit_args.input.name == "input.npy"


def test_fit_gender_takes_one_value_and_preserves_following_input():
    args = build_parser().parse_args(
        [
            "fit",
            "--profile",
            "rtpose.yaml",
            "--gender",
            "male",
            "/data/RT-Pose/186",
        ]
    )
    assert args.gender == "male"
    assert str(args.input) == "/data/RT-Pose/186"

    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["fit", "first-input", "second-input", "--profile", "rtpose"]
        )


def test_commands_do_not_expose_device_selection():
    pending = [build_parser(), build_visualizer_parser()]
    while pending:
        parser = pending.pop()
        for action in parser._actions:
            assert "--device" not in action.option_strings
            if isinstance(getattr(action, "choices", None), dict):
                pending.extend(action.choices.values())


def test_visualizer_model_root_is_relative_to_the_working_directory():
    args = build_visualizer_parser().parse_args(
        ["motion.npz", "--output", "preview.png"]
    )

    assert args.model_root == Path("models/smpl_models")


@pytest.mark.parametrize(
    "old_command",
    (
        "validate-amass",
        "summary",
        "inspect-frame",
        "model-summary",
        "generate-profile",
        "fit-shape",
        "fit-pose",
        "fit-sequence",
        "visualize-mesh",
        "source-inspect",
        "source-fit-shape",
        "source-convert",
        "cmu-inspect",
        "cmu-fit-shape",
        "cmu-convert",
    ),
)
def test_cli_does_not_expose_legacy_top_level_commands(old_command):
    with pytest.raises(SystemExit):
        build_parser().parse_args([old_command])


def test_source_command_requires_yaml_profile():
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "inspect",
                "source",
                "--skeleton",
                "subject.asf",
                "--motion",
                "motion.amc",
            ]
        )

    args = build_parser().parse_args(
        [
            "inspect",
            "source",
            "--skeleton",
            "subject.asf",
            "--motion",
            "motion.amc",
            "--profile",
            "cmu",
        ]
    )
    assert args.profile.name == "cmu.yaml"


def test_source_convert_accepts_output_file_or_directory(tmp_path):
    motion = tmp_path / "105_02.amc.txt"

    assert _conversion_output_path(
        tmp_path / "result.npz",
        motion,
    ) == tmp_path / "result.npz"
    assert _conversion_output_path(
        tmp_path / "outputs",
        motion,
    ) == tmp_path / "outputs" / "105_02.npz"

    invalid_file = tmp_path / "result.txt"
    invalid_file.touch()
    with pytest.raises(ValueError, match="directory or a filename ending in .npz"):
        _conversion_output_path(invalid_file, motion)


def test_source_convert_requires_gender_even_when_c3d_is_provided(capsys):
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "convert",
                "motion.amc",
                "--profile",
                "cmu",
                "--skeleton",
                "subject.asf",
                "--sync-metadata",
                "markers.c3d",
            ]
        )
    assert "requires --shape or --gender" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments, message",
    (
        (
            ["fit", "subject.asf", "--profile", "cmu", "--gender", "neutral", "--subject", "105"],
            "--subject applies only",
        ),
        (
            [
                "convert",
                "motion.amc",
                "--profile",
                "cmu",
                "--skeleton",
                "subject.asf",
                "--gender",
                "neutral",
                "--max-frames",
                "5",
            ],
            "direct-retarget conversion does not use --max-frames",
        ),
        (
            [
                "convert",
                "input.json",
                "--profile",
                "rtpose",
                "--gender",
                "neutral",
                "--skeleton",
                "subject.asf",
            ],
            "positional conversion does not use --skeleton",
        ),
    ),
)
def test_profile_incompatible_options_are_rejected(arguments, message, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(arguments)
    assert message in capsys.readouterr().err


def test_validate_amass_command_reports_timing(tmp_path, capsys):
    path = tmp_path / "motion.npz"
    write_amass_smpl(
        path,
        poses=np.zeros((3, 72)),
        trans=np.zeros((3, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=20.0,
        world_up_axis="z",
        world_forward_axis="-y",
        source_capture_times=np.asarray([14.3, 14.35, 14.4]),
        source_dataset_indices=np.asarray([81, 82, 83], dtype=np.int64),
        source_start_time_seconds=np.asarray(14.3, dtype=np.float64),
        source_start_dataset_index=np.asarray(81, dtype=np.int64),
        source_start_frame_id=np.asarray("000145"),
    )

    assert main(["inspect", "amass", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["frames"] == 3
    assert payload["mocap_framerate"] == 20.0
    assert payload["duration_seconds"] == pytest.approx(0.15)
    assert payload["last_timestamp_seconds"] == pytest.approx(0.1)
    assert payload["source_timing_present"] is True
    assert payload["source_start_time_seconds"] == pytest.approx(14.3)
    assert payload["source_end_time_seconds"] == pytest.approx(14.4)
    assert payload["source_start_dataset_index"] == 81
    assert payload["source_end_dataset_index"] == 83
    assert payload["source_start_frame_id"] == "000145"


def test_visualize_accepts_amass_archive_without_pose_fit_diagnostics(
    tmp_path,
    monkeypatch,
    capsys,
):
    path = tmp_path / "cmu_motion.npz"
    output_dir = tmp_path / "diagnostics"
    write_amass_smpl(
        path,
        poses=np.zeros((3, 72)),
        trans=np.zeros((3, 3)),
        betas=np.zeros(10),
        gender="neutral",
        mocap_framerate=120.0,
        world_up_axis="z",
        world_forward_axis="-y",
    )
    calls = {}

    def fake_render(sequence, frame_indices, output_path, **kwargs):
        calls["frame_indices"] = frame_indices.copy()
        calls["output_path"] = output_path
        calls["device"] = kwargs["device"]
        return SimpleNamespace(output_path=output_path)

    monkeypatch.setattr("sparse2smpl.visualize.render_smpl_surface", fake_render)
    monkeypatch.setattr("sparse2smpl.cli.discover_device", lambda: "cpu")

    assert main(["visualize", str(path), "--output-dir", str(output_dir)]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["frames"] == 3
    assert payload["mesh_preview"] == str(output_dir / "mesh_preview.png")
    assert calls["frame_indices"].tolist() == [0, 1, 2]
    assert calls["output_path"] == output_dir / "mesh_preview.png"
    assert calls["device"] == "cpu"
