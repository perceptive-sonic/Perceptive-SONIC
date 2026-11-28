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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/utils/terrain_reset.py
# Description:
#     Terrain-aware root-height initialization.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Terrain-aware root-height initialization."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from gear_sonic.envs.manager_env.mdp.commands import TrackingCommand, _get_body_indexes


def snap_command_root_z_to_terrain(
    command: TrackingCommand,
    env_ids: torch.Tensor | Sequence[int],
    foot_body_names: list[str] | None = None,
    clearance_offset: float = 0.02,
) -> None:
    """Place robot root Z on the env terrain patch using motion foot clearance.

    Keeps motion XY / joints / orientation. Sets::

        root_z = terrain_z + (motion_anchor_z - motion_lowest_foot_z) + clearance_offset

    ``terrain_z`` prefers a live mesh height at the robot's current XY; falls
    back to coarse ``env_origins.z`` when the mesh query is unavailable.
    """
    if not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=command.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    if foot_body_names is None:
        foot_body_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    foot_ids = _get_body_indexes(command, foot_body_names)
    if len(foot_ids) == 0:
        foot_ids = [0]

    ref_anchor_z = command.anchor_pos_w[env_ids, 2]
    ref_foot_z = command.body_pos_w[env_ids][:, foot_ids, 2].amin(dim=-1)
    clearance = (ref_anchor_z - ref_foot_z).clamp(min=0.35, max=1.20)

    root_state = command.robot.data.root_state_w[env_ids].clone()
    origins_z = command._env.scene.env_origins[env_ids, 2]
    terrain_z = origins_z
    try:
        from .terrain_height_query import make_height_query_for_env

        hq = getattr(command, "_spawn_height_query", None)
        if hq is None:
            hq = make_height_query_for_env(command._env)
            command._spawn_height_query = hq
        mesh_z = hq.sample_heights(root_state[:, :2])
        if torch.is_tensor(mesh_z) and mesh_z.shape[0] == root_state.shape[0]:
            terrain_z = torch.where(torch.isfinite(mesh_z), mesh_z, origins_z)
    except Exception:
        terrain_z = origins_z
    root_state[:, 2] = terrain_z + clearance + clearance_offset
    command.robot.write_root_state_to_sim(root_state, env_ids=env_ids)


def snap_robot_feet_clearance_to_terrain(
    command: TrackingCommand,
    env_ids: torch.Tensor | Sequence[int],
    foot_body_names: list[str] | None = None,
    clearance_offset: float = 0.06,
    minimum_only: bool = False,
) -> None:
    """Lift/drop robot root so the lowest *robot* foot sits above the mesh.

    Use after joints change (e.g. ACCAD zero-DoF → default standing). Motion-ref
    clearance in :func:`snap_command_root_z_to_terrain` no longer matches the
    robot's foot–root geometry, which otherwise leaves ankles in the mesh.

    ``clearance_offset`` defaults higher than the motion-ref snap (0.02): ankle
    frames sit above the collision sole, so 2 cm ankle clearance still penetrates.
    """
    if not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=command.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    if foot_body_names is None:
        foot_body_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    # Prefer robot asset body indices (post-FK), not motion-lib body names.
    robot = command.robot
    try:
        foot_ids = [
            int(i)
            for i in robot.find_bodies(list(foot_body_names), preserve_order=True)[0]
        ]
    except Exception:
        foot_ids = _get_body_indexes(command, foot_body_names)
    if len(foot_ids) == 0:
        return

    root_state = robot.data.root_state_w[env_ids].clone()
    origins_z = command._env.scene.env_origins[env_ids, 2]
    foot_xy = robot.data.body_pos_w[env_ids][:, foot_ids, :2]
    # Query mesh under each foot; use the higher surface (worst penetration risk).
    terrain_z = origins_z
    try:
        from .terrain_height_query import make_height_query_for_env

        hq = getattr(command, "_spawn_height_query", None)
        if hq is None:
            hq = make_height_query_for_env(command._env)
            command._spawn_height_query = hq
        # (N, F) → sample each foot, then take max height per env.
        flat_xy = foot_xy.reshape(-1, 2)
        mesh_flat = hq.sample_heights(flat_xy)
        if torch.is_tensor(mesh_flat) and mesh_flat.numel() == flat_xy.shape[0]:
            mesh_feet = mesh_flat.reshape(env_ids.shape[0], len(foot_ids))
            mesh_z = torch.where(
                torch.isfinite(mesh_feet), mesh_feet, origins_z.unsqueeze(-1)
            ).amax(dim=-1)
            terrain_z = mesh_z
    except Exception:
        terrain_z = origins_z

    foot_z = robot.data.body_pos_w[env_ids][:, foot_ids, 2].amin(dim=-1)
    # Align both feet to the terrain, or lift only when one would penetrate it.
    delta = (terrain_z + float(clearance_offset)) - foot_z
    if minimum_only:
        delta = delta.clamp_min(0.0)
        if not bool((delta > 0.0).any()):
            return
    root_state[:, 2] = root_state[:, 2] + delta
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    command._env.scene.write_data_to_sim()
    command._env.sim.forward()
