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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/__init__.py
# Description:
#     MDP terms used by the Perceptive SONIC training environments.
#
# Version: 0.1.0
# Date: 2026-11-12

"""MDP terms used by the Perceptive SONIC training environments."""

from isaaclab.envs.mdp import (
    JointPositionActionCfg,
    base_ang_vel,
    base_lin_vel,
    height_scan,
    joint_pos_rel,
    joint_vel_rel,
    last_action,
    push_by_setting_velocity,
    randomize_rigid_body_mass,
    randomize_rigid_body_material,
    time_out,
)

try:
    from isaaclab_tasks.manager_based.locomotion.velocity.mdp import bad_orientation
except ModuleNotFoundError as exc:
    if exc.name != "isaaclab_tasks.manager_based":
        raise
    from isaaclab_tasks.core.velocity.mdp import bad_orientation

from .commands import TerrainAdaptiveTrackingCommandCfg, motion_completed
from .events import randomize_joint_default_pos, randomize_rigid_body_com
from .observations import (
    base_lin_vel_xy_ang_vel_z,
    delayed_visualizable_image,
    foot_xy_in_torso_yaw_frame,
)
from .terminations import PersistentPathNoProgress, bad_anchor_ori
from .utils import sonic_interface

__all__ = [
    "JointPositionActionCfg",
    "PersistentPathNoProgress",
    "TerrainAdaptiveTrackingCommandCfg",
    "bad_anchor_ori",
    "bad_orientation",
    "base_ang_vel",
    "base_lin_vel",
    "base_lin_vel_xy_ang_vel_z",
    "delayed_visualizable_image",
    "foot_xy_in_torso_yaw_frame",
    "height_scan",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
    "motion_completed",
    "push_by_setting_velocity",
    "randomize_joint_default_pos",
    "randomize_rigid_body_com",
    "randomize_rigid_body_mass",
    "randomize_rigid_body_material",
    "sonic_interface",
    "time_out",
]
