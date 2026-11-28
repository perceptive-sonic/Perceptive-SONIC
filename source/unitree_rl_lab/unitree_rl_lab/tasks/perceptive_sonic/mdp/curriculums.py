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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/curriculums.py
# Description:
#     Terrain curriculum and its scalar diagnostics.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Terrain curriculum and its scalar diagnostics."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter


def terrain_levels_motion_horizon(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    easy_replay_probability: float = 0.0,
    easy_replay_max_level: int = 2,
) -> torch.Tensor:
    """One-shot terrain curriculum: finish horizon → +1, hard fail → −1.

    Called on episode reset **before** scene / command reset.

    * **Success** — ``termination_manager.time_outs`` (motion / episode horizon
      completed without a hard kill).
    * **Failure** — hard termination ``terminated ∧ ¬time_outs`` (fall /
      ``bad_orientation`` / other non-timeout dones).

    Optional easy replay samples a temporary row uniformly from L0..L2 at
    reset, keeping the terrain column unchanged. Replay outcomes NEVER
    promote/demote the saved competence level; ordinary low-level episodes
    still do. Labels/rewards/PPO data from replay remain normal training data.
    The released configuration uses the zero-replay default.

    No streaks, path-ratio gates, reward-term scores, or illegal-contact
    metrics. Level clamps/recycling follow ``TerrainImporter.update_env_origins``.
    """
    del asset_cfg
    probability = float(easy_replay_probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("easy_replay_probability must be in [0, 1]")
    if int(easy_replay_max_level) != easy_replay_max_level or easy_replay_max_level < 0:
        raise ValueError("easy_replay_max_level must be a non-negative integer")
    terrain: TerrainImporter = env.scene.terrain
    env_ids_t = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if env_ids_t.numel() == 0:
        return torch.mean(terrain.terrain_levels.float())
    if terrain.terrain_origins is None:
        return torch.mean(terrain.terrain_levels.float())
    tm = env.termination_manager
    timed_out = tm.time_outs[env_ids_t].to(dtype=torch.bool)
    hard_fail = tm.terminated[env_ids_t].to(dtype=torch.bool) & ~timed_out
    move_up = timed_out
    move_down = hard_fail & ~move_up
    replay = getattr(env, "_terrain_easy_replay_episode", None)
    if probability > 0.0 or replay is not None:
        if replay is None:
            env._terrain_easy_replay_episode = torch.zeros_like(
                terrain.terrain_levels, dtype=torch.bool
            )
            env._terrain_competence_levels = terrain.terrain_levels.clone()
            replay = env._terrain_easy_replay_episode
        competence = env._terrain_competence_levels
        was_replay = replay[env_ids_t]
        terrain.terrain_levels[env_ids_t] = torch.where(
            was_replay, competence[env_ids_t], terrain.terrain_levels[env_ids_t]
        )
        eligible = ~was_replay
        eligible &= env.episode_length_buf[env_ids_t] > 0
        move_up = move_up & eligible
        move_down = move_down & eligible
        terrain.update_env_origins(env_ids_t, move_up, move_down)
        competence[env_ids_t] = terrain.terrain_levels[env_ids_t]
        next_replay = torch.rand(env_ids_t.numel(), device=env.device) < probability
        replay[env_ids_t] = next_replay
        replay_ids = env_ids_t[next_replay]
        max_easy = min(
            int(easy_replay_max_level), int(terrain.terrain_origins.shape[0]) - 1
        )
        terrain.terrain_levels[replay_ids] = torch.randint(
            max_easy + 1,
            (replay_ids.numel(),),
            device=env.device,
            dtype=terrain.terrain_levels.dtype,
        )
        terrain.env_origins[env_ids_t] = terrain.terrain_origins[
            terrain.terrain_levels[env_ids_t], terrain.terrain_types[env_ids_t]
        ]
        return torch.mean(terrain.terrain_levels.float())
    terrain.update_env_origins(env_ids_t, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def r3a_curriculum_gate_log(
    env: ManagerBasedRLEnv, env_ids: Sequence[int]
) -> dict[str, torch.Tensor] | None:
    """Expose scalar curriculum diagnostics to TensorBoard."""
    del env_ids
    dbg = getattr(env, "_perceptive_sonic_r3a_curriculum_debug", None)
    if not isinstance(dbg, dict) or not dbg:
        return None
    out: dict[str, torch.Tensor] = {}
    for key, value in dbg.items():
        if torch.is_tensor(value):
            if value.numel() != 1:
                value = value.float().mean()
            out[key] = value.detach().reshape(())
        else:
            out[key] = torch.as_tensor(value, device=env.device, dtype=torch.float32)
    return out
