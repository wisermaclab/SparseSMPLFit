# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

import json

import yaml

from sparse2smpl.cli import main
from sparse2smpl.profile_template import parse_bvh_skeleton, render_profile_template


MINIMAL_BVH = """\
HIERARCHY
ROOT Hips
{
  OFFSET 0.0 0.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 1.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Head
    {
      OFFSET 0.0 1.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0.0 0.2 0.0
      }
    }
  }
  JOINT LeftArm
  {
    OFFSET 0.5 0.8 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
  }
}
MOTION
Frames: 1
Frame Time: 0.0333333
0 0 0 0 0 0 0 0 0 0 0 0
"""


def test_parse_bvh_skeleton_uses_named_joints_and_edges():
    skeleton = parse_bvh_skeleton(MINIMAL_BVH)

    assert skeleton.joints == ("Hips", "Spine", "Head", "LeftArm")
    assert skeleton.edges == (
        ("hips_spine", "Hips", "Spine"),
        ("spine_head", "Spine", "Head"),
        ("hips_leftarm", "Hips", "LeftArm"),
    )
    assert skeleton.tree_lines == (
        "Hips",
        "|-- Spine",
        "|   `-- Head",
        "`-- LeftArm",
    )


def test_render_profile_template_prefills_joint_names_edges_and_todos():
    skeleton = parse_bvh_skeleton(MINIMAL_BVH)
    text = render_profile_template(skeleton, name="demo_profile")
    raw = yaml.safe_load(text)

    assert raw["name"] == "demo_profile"
    assert raw["dataset"]["loader"] == "npy_sequence"
    assert raw["joint_names"] == {
        0: "Hips",
        1: "Spine",
        2: "Head",
        3: "LeftArm",
    }
    assert raw["source_edges"] == [
        ["hips_spine", "Hips", "Spine"],
        ["spine_head", "Spine", "Head"],
        ["hips_leftarm", "Hips", "LeftArm"],
    ]
    assert "# Source kinematic tree:" in text
    assert "targets:" in text
    assert "TODO: map observed source joints to SMPL joints or mesh vertices" in text


def test_generate_profile_cli_writes_template(tmp_path, capsys):
    bvh_path = tmp_path / "Demo Skeleton.bvh"
    output_path = tmp_path / "profile.yaml"
    bvh_path.write_text(MINIMAL_BVH)

    assert main(["profile", str(bvh_path), "--output", str(output_path)]) == 0

    payload = json.loads(capsys.readouterr().out)
    raw = yaml.safe_load(output_path.read_text())
    assert payload == {
        "joints": 4,
        "output_path": str(output_path),
        "profile": "demo_skeleton",
        "source_edges": 3,
    }
    assert raw["name"] == "demo_skeleton"
    assert raw["joint_names"][0] == "Hips"
