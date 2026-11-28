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
# File: - tests/test_release_training_parity.py
# Description:
#     Static checks against the released training configuration snapshots.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Static checks against the released training configuration snapshots."""

import ast
from collections.abc import Mapping
from itertools import accumulate
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic"


def _classes(path):
    return {
        node.name: node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef)
    }


def _value(node, symbols=None):
    symbols = symbols or {}
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_value(item, symbols) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {
            _value(key, symbols): _value(value, symbols)
            for key, value in zip(node.keys, node.values)
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand, symbols)
    if isinstance(node, ast.BinOp):
        left, right = _value(node.left, symbols), _value(node.right, symbols)
        try:
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Pow):
                return left**right
        except TypeError:
            pass
    if isinstance(node, ast.Name) and node.id in symbols:
        return symbols[node.id]
    if isinstance(node, ast.Call):
        func = ast.unparse(node.func)
        if func in ("deepcopy", "list"):
            return _value(node.args[0], symbols)
        if func.endswith("SceneEntityCfg"):
            return {
                "name": _value(node.args[0], symbols),
                **{arg.arg: _value(arg.value, symbols) for arg in node.keywords},
            }
        return {
            "func": func,
            "args": [_value(arg, symbols) for arg in node.args],
            "kwargs": {arg.arg: _value(arg.value, symbols) for arg in node.keywords},
        }
    return ast.unparse(node)


def _fields(cls, symbols=None):
    fields = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            fields[node.target.id] = _value(node.value, symbols)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            fields[node.targets[0].id] = _value(node.value, symbols)
    return fields


def _snapshot(role, kind):
    # These checked-in snapshots preserve the original training values.
    return yaml.unsafe_load((ROOT / f"policy/{role}/params/{kind}.yaml").read_text())


def _canonical(value):
    if isinstance(value, Mapping):
        if "name" in value and "joint_ids" in value:
            return {
                key: _canonical(item)
                for key, item in value.items()
                if key in ("name", "body_names", "joint_names", "preserve_order")
                and item is not None
                and not (key == "preserve_order" and item is False)
            }
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    return value


def _term(value):
    if value is None:
        return None
    kwargs = value["kwargs"]
    return {
        "func": kwargs["func"].split(".")[-1],
        **{key: kwargs[key] for key in ("weight", "params", "mode", "interval_range_s", "time_out") if key in kwargs},
    }


def _snapshot_term(value):
    if value is None:
        return None
    return {
        "func": value["func"].split(":")[-1],
        **{key: value[key] for key in ("weight", "params", "mode", "interval_range_s", "time_out") if key in value and value[key] is not None},
    }


def test_teacher_rewards_events_curriculum_and_terminations_match_training_snapshot():
    module = ast.parse((TASK / "perceptive_sonic_env_cfg.py").read_text())
    classes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
    constants = {
        node.targets[0].id: _value(node.value)
        for node in module.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    snapshot = _snapshot("teacher", "env")
    for section, cls in (
        ("rewards", "RewardsCfg"),
        ("events", "EventCfg"),
        ("terminations", "TerminationsCfg"),
    ):
        actual = _fields(classes[cls], constants)
        expected = snapshot[section]
        assert set(actual) == set(expected)
        for name in expected:
            left = _term(actual[name])
            right = _snapshot_term(expected[name])
            if left is not None and right is not None:
                left.setdefault("params", {})
                right.setdefault("params", {})
                left.setdefault("time_out", False)
                right.setdefault("time_out", False)
            assert _canonical(left) == _canonical(right), f"{section}.{name}"

    curriculum = _fields(classes["CurriculumCfg"])
    for name, expected in snapshot["curriculum"].items():
        assert _canonical(_term(curriculum[name])) == _canonical(_snapshot_term(expected))
    assert curriculum["terrain_easy_replay"] is None


def test_teacher_terrain_columns_and_parameters_match_training_snapshot():
    tree = ast.parse((TASK / "terrain_cfg.py").read_text())
    terrain = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "TERRAIN_CFG" for target in node.targets)
    )
    actual = {arg.arg: _value(arg.value) for arg in terrain.keywords}
    expected = _snapshot("teacher", "env")["scene"]["terrain"]["terrain_generator"]
    for key, value in actual.items():
        if key != "sub_terrains":
            assert _canonical(value) == _canonical(expected[key]), key
    actual_terrains = actual["sub_terrains"]
    assert set(actual_terrains) == set(expected["sub_terrains"])
    for name, term in actual_terrains.items():
        for key, value in term["kwargs"].items():
            if key != "proportion":
                assert _canonical(value) == _canonical(expected["sub_terrains"][name][key]), (name, key)

    def columns(weights):
        cdf = list(accumulate(weight / sum(weights) for weight in weights))
        names = list(actual_terrains)
        return [names[next(index for index, edge in enumerate(cdf) if col / 33 + 0.001 < edge)] for col in range(33)]

    assert columns([term["kwargs"]["proportion"] for term in actual_terrains.values()]) == columns(
        [term["proportion"] for term in expected["sub_terrains"].values()]
    )
    # The Student release intentionally replaces its original scattered boxes.
    student_terrain = _snapshot("student", "env")["scene"]["terrain"]["terrain_generator"]["sub_terrains"]
    assert "scattered_boxes" in student_terrain and "scattered_boxes" not in actual_terrains


def test_network_and_optimizer_settings_match_training_snapshots():
    for role in ("teacher", "student"):
        path = TASK / f"agents/rsl_rl_perceptive_sonic_{role}_cfg.py"
        classes = _classes(path)
        snapshot = _snapshot(role, "agent")
        names = (
            ("policy", f"PerceptiveSonic{role.title()}PolicyCfg"),
            ("algorithm", f"PerceptiveSonic{role.title()}{'PPO' if role == 'teacher' else 'BC'}Cfg"),
        )
        for section, cls in names:
            actual = _fields(classes[cls])
            for key, value in snapshot[section].items():
                if key in ("sonic_checkpoint", "sonic_ckpt_version", "motion_ref_dims", "sonic_module_cfg", "delta_a_active_joint_names"):
                    continue
                assert key in actual
                assert _canonical(actual[key]) == _canonical(value), (role, section, key)

    teacher_module = ast.parse((TASK / "agents/rsl_rl_perceptive_sonic_teacher_cfg.py").read_text())
    constants = {
        node.targets[0].id: _value(node.value)
        for node in teacher_module.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    teacher_policy = _snapshot("teacher", "agent")["policy"]
    assert constants["SONIC_MODULE_CFG"] == teacher_policy["sonic_module_cfg"]
    assert _canonical(constants["SONIC_MOTION_REF_DIMS"]) == _canonical(teacher_policy["motion_ref_dims"])
    joints = ast.parse((ROOT / "rsl_rl/rsl_rl/modules/perceptive_sonic_teacher/joint_residual.py").read_text())
    joint_fields = {
        node.target.id: _value(node.value)
        for node in joints.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    joint_order = [
        joint_fields["G1_29DOF_SDK_JOINT_ORDER"][index]
        for index in joint_fields["G1_29DOF_ACTION_TO_SDK_INDEX"]
    ]
    assert joint_order == teacher_policy["delta_a_active_joint_names"]


def test_training_observation_and_motion_inputs_match_snapshots():
    classes = _classes(TASK / "perceptive_sonic_env_cfg.py")
    groups = {
        node.name: node
        for node in classes["ObservationsCfg"].body
        if isinstance(node, ast.ClassDef)
    }
    active = {
        "PolicyCfg": "policy",
        "TeacherPerceptionCfg": "teacher_perception",
        "PerceptionCfg": "perception",
        "MotionRefG1Cfg": "motion_ref",
        "CriticCfg": "critic",
        "FootXyScannerCfg": "foot_xy_scanner",
    }
    teacher = _snapshot("teacher", "env")
    student = _snapshot("student", "env")
    meta = {"concatenate_terms", "concatenate_dim", "enable_corruption", "history_length", "flatten_history_dim"}
    for class_name, group_name in active.items():
        snapshot = teacher["observations"].get(group_name) or student["observations"][group_name]
        actual = _fields(groups[class_name])
        terms = {name for name, value in actual.items() if isinstance(value, dict) and value.get("func", "").endswith("ObsTerm")}
        assert terms == set(snapshot) - meta, group_name
        for name in terms:
            assert actual[name]["kwargs"]["func"].split(".")[-1] == snapshot[name]["func"].split(":")[-1]

    motion = _fields(classes["CommandsCfg"])["motion"]["kwargs"]
    expected = teacher["commands"]["motion"]
    for key in ("max_num_load_motions", "sample_start_with_episode_horizon", "start_from_first_frame"):
        assert _canonical(motion[key]) == _canonical(expected[key]), key
    assert "motion_family_sampling" not in motion and expected["motion_family_sampling"] is None
    assert "hard_pair_sampling" not in motion and expected["hard_pair_sampling"] == {"enabled": False}
    assert motion["rebase_rsi_xy_to_env_origin"] is True


def test_student_uses_original_effective_depth_cadence():
    tree = ast.parse((TASK / "perceptive_sonic_env_cfg.py").read_text())
    student = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PerceptiveSonicStudentEnvCfg")
    post = next(node for node in student.body if isinstance(node, ast.FunctionDef) and node.name == "__post_init__")
    assignments = {ast.unparse(node.targets[0]): node.value for node in post.body if isinstance(node, ast.Assign) and len(node.targets) == 1}
    assert ast.unparse(assignments["self.scene.camera.update_period"]) == "2 * self.decimation * self.sim.dt"
    assert _value(assignments["self.scene.camera.data_histories"]) == {"distance_to_image_plane_noised": 32}
    assert 2 * 4 * 0.005 == 0.04  # 25 Hz at 50 Hz policy control.
