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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/utils/sonic_interface.py
# Description:
#     Frozen SONIC robot, reference observations, and motion database
#     interface.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Frozen SONIC robot, reference observations, and motion database interface."""

from __future__ import annotations

import os
from pathlib import Path

import gear_sonic
from gear_sonic.envs.manager_env.mdp.observations import (
    command_multi_future,
    gravity_dir,
    motion_anchor_ori_b,
    motion_anchor_ori_b_mf,
    motion_anchor_pos_b,
    robot_body_ori_b,
    robot_body_pos_b,
)
from gear_sonic.envs.manager_env.robots.g1 import (
    G1_ISAACLAB_TO_MUJOCO_MAPPING,
    G1_MODEL_12_ACTION_SCALE,
)

GEAR_SONIC_MJCF_DIR = (
    Path(gear_sonic.__file__).resolve().parent / "data/assets/robot_description/mjcf"
)


def resolve_motion_lib_roots() -> str:
    """Resolve the single train or test database directory."""
    configured = os.environ.get("PERCEPTIVE_SONIC_MOTION_LIBS", "").strip()
    if not configured or os.pathsep in configured:
        raise ValueError("Set PERCEPTIVE_SONIC_MOTION_LIBS to one database directory")
    root = Path(configured).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    return str(root)


__all__ = [
    "G1_ISAACLAB_TO_MUJOCO_MAPPING",
    "G1_MODEL_12_ACTION_SCALE",
    "GEAR_SONIC_MJCF_DIR",
    "command_multi_future",
    "gravity_dir",
    "motion_anchor_ori_b",
    "motion_anchor_ori_b_mf",
    "motion_anchor_pos_b",
    "resolve_motion_lib_roots",
    "robot_body_ori_b",
    "robot_body_pos_b",
]
