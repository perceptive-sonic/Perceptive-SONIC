# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
#  limitations under the License.
#
# File: - tests/test_release_contract.py
# Description:
#     Portable release checks that do not start Isaac Sim.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Portable release checks that do not start Isaac Sim."""

import ast
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_matched_sonic_robot_asset_is_frozen():
    path = (
        ROOT / "source/unitree_rl_lab/unitree_rl_lab/assets/robots/sonic_g1_nodex.urdf"
    )
    with path.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == (
            "dbc8471004e9b0b85c27a4ebc1f0d90a727c1cf7ca9ef507b805596f2004d64b"
        )


def test_pico_example_preserves_raw_capture():
    sample = ROOT / "data/example_motions/pico_vr_example"
    with (sample / "pico_vr_example.npz").open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == (
            "9b66a7bcfcc9bd93b0bd8ce888b61dc856f96518bff633b7d878432bc5d14f8e"
        )
    manifest = json.loads((sample / "manifest.json").read_text())
    assert (manifest["key"], manifest["frames"], manifest["trim_start_s"]) == (
        "pico_vr_example",
        1986,
        5.0,
    )
    for part in ("robot", "smpl"):
        assert (sample / f"motion_lib/{part}/pico_vr_example.pkl").is_file()
    assert not (sample.parent / "G1_motions").exists()


def test_database_membership_is_frozen():
    manifest = ROOT / "configs/database"
    rows = [
        json.loads(line)
        for line in (manifest / "sources.jsonl").read_text().splitlines()
    ]
    for split, expected in (("train", 18562), ("test", 7889)):
        keys = (manifest / f"{split}_keys.txt").read_text().splitlines()
        assert len(keys) == len(set(keys)) == expected
        assert set(keys) == {row["key"] for row in rows if row["split"] == split}
    assert {row["source"] for row in rows} == {
        "bones",
        "motiondecode",
        "amass_scalebfm",
    }


@pytest.mark.parametrize("directory", ["policy", "deploy/policy"])
def test_released_policy_files_match_manifest(directory):
    root = ROOT / directory
    data = json.loads((root / "manifest.json").read_text())
    assert len(data["artifacts"]) == 2
    for item in data["artifacts"]:
        path = root / item["path"]
        assert path.stat().st_size == item["bytes"]
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        assert digest == item["sha256"]


def test_student_depth_architecture_matches_checkpoint():
    import torch

    path = (
        ROOT
        / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/agents/rsl_rl_perceptive_sonic_student_cfg.py"
    )
    tree = ast.parse(path.read_text())
    policy = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "PerceptiveSonicStudentPolicyCfg"
    )
    fields = {
        node.target.id: ast.literal_eval(node.value)
        for node in policy.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id
        in {"depth_in_channels", "depth_use_full_sequence", "depth_temporal_attention"}
    }
    assert fields == {
        "depth_in_channels": 10,
        "depth_use_full_sequence": True,
        "depth_temporal_attention": False,
    }
    state = torch.load(
        ROOT / "policy/student/depth_student.pt", map_location="cpu", weights_only=False
    )
    keys = state["model_state_dict"]
    assert "student_module.depth_encoder.cnn.0.weight" in keys
    assert keys["student_module.depth_encoder.cnn.0.weight"].shape[1] == 10
    assert not any("depth_encoder.frame_encoder" in key for key in keys)
