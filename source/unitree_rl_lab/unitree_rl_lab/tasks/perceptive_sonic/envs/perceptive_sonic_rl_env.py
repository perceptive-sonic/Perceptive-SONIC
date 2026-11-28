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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/envs/perceptive_sonic_rl_env.py
# Description:
#     Manager-based RL environment with episode reward-rate logging.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Manager-based RL environment with episode reward-rate logging."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.envs import ManagerBasedRLEnv


if TYPE_CHECKING:
    from isaaclab.managers import RewardManager


def lived_episode_reward_rates(
    episode_sums: torch.Tensor,
    lived_steps: torch.Tensor,
    *,
    step_dt: float,
    max_episode_length_s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute reward rates using elapsed and configured episode durations.

    Returns:
        lived_rate: ``mean(sum_i / lived_s_i)``
        max_norm_rate: ``mean(sum) / max_episode_length_s``
        mean_lived_s: mean lived episode length in seconds
    """
    if episode_sums.ndim != 1:
        raise ValueError(f"episode_sums must be 1-D, got {tuple(episode_sums.shape)}")
    if lived_steps.shape != episode_sums.shape:
        raise ValueError(
            f"lived_steps shape {tuple(lived_steps.shape)} != "
            f"episode_sums shape {tuple(episode_sums.shape)}"
        )
    dt = float(step_dt)
    max_s = float(max_episode_length_s)
    if dt <= 0.0 or max_s <= 0.0:
        raise ValueError("step_dt and max_episode_length_s must be positive")

    lived_s = lived_steps.to(dtype=torch.float32) * dt
    lived_s = torch.clamp(lived_s, min=dt)
    lived_rate = torch.mean(episode_sums / lived_s)
    max_norm_rate = torch.mean(episode_sums) / max_s
    return lived_rate, max_norm_rate, torch.mean(lived_s)


def install_lived_episode_reward_logging(reward_manager: RewardManager) -> None:
    """Log each reward term per second lived in the episode."""

    def reset(env_ids: Sequence[int] | slice | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        env = reward_manager._env
        lived_steps = env.episode_length_buf[env_ids]
        extras: dict[str, torch.Tensor] = {}
        mean_lived_s = None
        for name, episode_sums in reward_manager._episode_sums.items():
            lived_rate, max_norm_rate, mean_lived_s = lived_episode_reward_rates(
                episode_sums[env_ids],
                lived_steps,
                step_dt=float(env.step_dt),
                max_episode_length_s=float(env.max_episode_length_s),
            )
            extras[f"Episode_Reward/{name}"] = lived_rate
            extras[f"Episode_Reward_MaxNorm/{name}"] = max_norm_rate
            episode_sums[env_ids] = 0.0
        if mean_lived_s is not None:
            extras["Diagnostics/mean_lived_episode_length_s"] = mean_lived_s
            extras["Diagnostics/lived_over_max_episode_s"] = mean_lived_s / float(
                env.max_episode_length_s
            )
        for term_cfg in reward_manager._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        return extras

    reward_manager.reset = reset  # type: ignore[method-assign]


class PerceptiveSonicRLEnv(ManagerBasedRLEnv):
    """Environment shared by the Teacher and Student training tasks."""

    def load_managers(self) -> None:
        super().load_managers()
        install_lived_episode_reward_logging(self.reward_manager)
