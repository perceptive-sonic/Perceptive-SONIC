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
# File: - tests/test_release_deploy_contract.py
# Description:
#     Static contracts for the released Student ONNX deployment.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Static contracts for the released Student ONNX deployment."""

import ast
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "policy/student"
DEPLOY_POLICY = ROOT / "deploy/policy"
HEADER = ROOT / "deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp"


def _array(source, name, constants):
    match = re.search(
        rf"const std::array<[^>]+>\s+{name}\s*=\s*\{{(.*?)\}};",
        source,
        re.S,
    )
    assert match is not None, name
    expressions = "\n".join(line.split("//", 1)[0] for line in match.group(1).splitlines())
    values = [
        eval(expression.strip(), {"__builtins__": {}}, constants)
        for expression in expressions.split(",")
        if expression.strip()
    ]
    assert len(values) == 29
    return values


def test_student_onnx_external_data_and_io_shapes():
    onnx = pytest.importorskip("onnx")
    model_path = DEPLOY_POLICY / "depth_student.onnx"
    data_path = DEPLOY_POLICY / "depth_student.onnx.data"
    assert model_path.is_file() and data_path.is_file()
    model = onnx.load(str(model_path), load_external_data=False)
    locations = {
        entry.value
        for tensor in model.graph.initializer
        for entry in tensor.external_data
        if entry.key == "location"
    }
    assert locations == {data_path.name}
    inputs = {
        item.name: [axis.dim_value for axis in item.type.tensor_type.shape.dim]
        for item in model.graph.input
    }
    assert inputs == {
        "proprio": [0, 930],
        "encoder_obs": [0, 1751],
        "depth": [0, 10, 18, 32],
    }
    assert [item.name for item in model.graph.output] == ["action"]
    onnx.checker.check_model(str(model_path))


def test_onboard_action_order_and_actuator_values_match_student_snapshot():
    source = HEADER.read_text()
    constants = {}
    for name, expression in re.findall(r"const double (\w+)\s*=\s*([^;]+);", source):
        try:
            constants[name] = eval(expression, {"__builtins__": {}}, constants)
        except (NameError, SyntaxError):
            pass
    deployed = yaml.safe_load((POLICY / "params/deploy.yaml").read_text())
    index = deployed["joint_ids_map"]
    assert _array(source, "mujoco_to_isaaclab", constants) == index

    def in_sdk_order(values):
        result = [None] * 29
        for isaac_index, sdk_index in enumerate(index):
            result[sdk_index] = values[isaac_index]
        return result

    # Deployment uses the nominal pose, not startup-randomized snapshot offsets.
    env = yaml.unsafe_load((POLICY / "params/env.yaml").read_text())
    robot_source = ROOT / "source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py"
    tree = ast.parse(robot_source.read_text())
    sdk_names = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "G1_JOINT_SDK_NAMES"
                for target in node.targets)
    )
    nominal_angles = [0.0] * len(sdk_names)
    for pattern, angle in env["scene"]["robot"]["init_state"]["joint_pos"].items():
        for index_sdk, name in enumerate(sdk_names):
            if re.fullmatch(pattern, name):
                nominal_angles[index_sdk] = angle

    actions = deployed["actions"]["JointPositionAction"]
    expected = {
        "g1_action_scale": (in_sdk_order(actions["scale"]), 5e-4),
        "default_angles": (nominal_angles, 1e-8),
        "kps": (deployed["stiffness"], 0.05),
        "kds": (deployed["damping"], 0.005),
    }
    for name, (target, tolerance) in expected.items():
        actual = _array(source, name, constants)
        assert max(abs(a - b) for a, b in zip(actual, target)) < tolerance, name


@pytest.fixture
def standalone_deploy(tmp_path):
    deploy = tmp_path / "standalone deploy"
    shutil.copytree(
        ROOT / "deploy",
        deploy,
        ignore=shutil.ignore_patterns("build", "logs", "planner", "*.onnx", "*.data", "*.trt"),
    )
    binary = deploy / "build/perceptive_sonic_deploy"
    binary.parent.mkdir(parents=True)
    binary.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    binary.chmod(0o755)
    return deploy


@pytest.mark.parametrize("run_inside_deploy", [True, False])
def test_deploy_launcher_selects_explicit_onnx(tmp_path, standalone_deploy, run_inside_deploy):
    deploy = standalone_deploy
    launcher = deploy / "run.sh"

    default = deploy / "policy/depth_student.onnx"
    custom = tmp_path / "new_student/depth_student.onnx"
    for model in (default, custom):
        model.parent.mkdir(parents=True, exist_ok=True)
        model.touch()
        model.with_name(model.name + ".data").touch()

    command = ["bash", str(launcher), "enp5s0", str(tmp_path), "--input-type", "keyboard"]
    env = os.environ.copy()
    env.pop("PERCEPTIVE_SONIC_ONNX", None)
    options = {
        "cwd": deploy if run_inside_deploy else tmp_path,
        "env": env,
        "capture_output": True,
        "text": True,
        "check": True,
    }
    selected = subprocess.run(command + ["--policy-file", str(custom)], **options)
    args = selected.stdout.splitlines()
    assert args[:3] == ["enp5s0", str(custom), str(tmp_path)]
    assert "--policy-file" not in args
    assert args[-2:] == ["--input-type", "keyboard"]

    local = subprocess.run(command, **options)
    args = local.stdout.splitlines()
    assert args[1] == str(default)
    assert args[args.index("--obs-config") + 1] == str(deploy / "config/observation.yaml")
    assert "--perceptive-policy" in args and "--depth-camera" in args

    env["PERCEPTIVE_SONIC_ONNX"] = str(custom)
    configured = subprocess.run(command, **options)
    assert configured.stdout.splitlines()[1] == str(custom)

    overridden = subprocess.run(command + ["--policy-file", str(default)], **options)
    assert overridden.stdout.splitlines()[1] == str(default)


@pytest.mark.parametrize("missing_file", ["depth_student.onnx", "depth_student.onnx.data"])
def test_standalone_deploy_requires_both_model_files(tmp_path, standalone_deploy, missing_file):
    deploy = standalone_deploy
    for name in ("depth_student.onnx", "depth_student.onnx.data"):
        if name != missing_file:
            (deploy / "policy" / name).touch()
    env = os.environ.copy()
    env.pop("PERCEPTIVE_SONIC_ONNX", None)
    result = subprocess.run(
        ["bash", str(deploy / "run.sh"), "enp5s0", str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "Missing ONNX model or external data file" in result.stderr
    assert str(deploy / "policy") in result.stderr
    assert result.stdout == ""


def test_perceptive_observation_config_matches_network_inputs():
    config = yaml.safe_load((ROOT / "deploy/config/observation.yaml").read_text())
    source = (HEADER.parent.parent / "src/g1_deploy_onnx_ref.cpp").read_text()
    dimensions = {
        name: int(dim) for name, dim in re.findall(
            r'\{\s*"([^"\n]+)"\s*,\s*(\d+)\s*,', source
        )
    }
    enabled = [item["name"] for item in config["observations"] if item["enabled"]]
    assert enabled == [
        "his_base_angular_velocity_10frame_step1",
        "his_body_joint_positions_10frame_step1",
        "his_body_joint_velocities_10frame_step1",
        "his_last_actions_10frame_step1",
        "his_gravity_dir_10frame_step1",
    ]
    assert sum(dimensions[name] for name in enabled) == 930
    encoder = [item["name"] for item in config["encoder"]["encoder_observations"]
               if item["enabled"]]
    assert sum(dimensions[name] for name in encoder) == 1751
    assert [item["mode_id"] for item in config["encoder"]["encoder_modes"]] == [0, 1, 2]


def test_cpp_observation_parser_matches_perceptive_dimension(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("A C++ compiler is required for the observation parser check")
    source = tmp_path / "check_observation.cpp"
    source.write_text(r'''#include "observation_config.hpp"
#include <map>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto cfg = ObservationConfigParser::ParseFullConfig(argv[1]);
    const std::map<std::string, size_t> dims = {
        {"token_state", static_cast<size_t>(cfg.encoder.dimension)},
        {"his_base_angular_velocity_10frame_step1", 30},
        {"his_body_joint_positions_10frame_step1", 290},
        {"his_body_joint_velocities_10frame_step1", 290},
        {"his_last_actions_10frame_step1", 290},
        {"his_gravity_dir_10frame_step1", 30},
    };
    size_t total = 0;
    for (const auto& item : cfg.observations) {
        if (item.enabled) total += dims.at(item.name);
    }
    return total == 930 ? 0 : 1;
}
''')
    binary = tmp_path / "check_observation"
    subprocess.run([compiler, "-std=c++20", "-I", str(HEADER.parent),
                    str(source), "-o", str(binary)], check=True, capture_output=True)
    subprocess.run([str(binary), str(ROOT / "deploy/config/observation.yaml")],
                   check=True, capture_output=True)
