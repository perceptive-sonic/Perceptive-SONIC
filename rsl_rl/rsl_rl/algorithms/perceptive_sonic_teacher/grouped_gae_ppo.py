# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Teacher PPO with per-group critics (task / terrain / optional safety)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from rsl_rl.algorithms.perceptive_sonic_teacher.grouped_gae import (
    combine_group_advantages,
    gae_advantages_and_returns,
    standardize_group_advantages,
)
from rsl_rl.algorithms.perceptive_sonic_teacher.ppo import PerceptiveSonicTeacherPPO


class PerceptiveSonicTeacherGroupedGAEPPO(PerceptiveSonicTeacherPPO):
    """N-head GAE: task remainder vs extra env-term groups.

    Two-head (default): ``A = normalize(A_task + A_terrain)`` with terrain
    terms from ``foothold_reward_terms``. Three-head: add ``safety_reward_terms``.
    Each head has its own return target. Timeout bootstrap is per group.
    """

    def __init__(
        self,
        policy,
        foothold_reward_terms: Sequence[str] | None = None,
        safety_reward_terms: Sequence[str] | None = None,
        balance_group_advantages: bool = False,
        group_advantage_min_std: float = 1.0e-6,
        group_names: Sequence[str] | None = None,
        **kwargs,
    ):
        super().__init__(policy, **kwargs)
        terrain = [str(n) for n in (foothold_reward_terms or ("foot_imagined_support",))]
        if not terrain:
            raise ValueError("PerceptiveSonicTeacherGroupedGAEPPO needs foothold_reward_terms.")
        safety = [str(n) for n in (safety_reward_terms or ())]
        overlap = set(terrain) & set(safety)
        if overlap:
            raise ValueError(f"Terrain and safety GAE terms overlap: {sorted(overlap)}")
        self.foothold_reward_terms = tuple(terrain)
        self.safety_reward_terms = tuple(safety)
        self._extra_term_groups: tuple[tuple[str, ...], ...] = (self.foothold_reward_terms,)
        default_names: tuple[str, ...] = ("task", "terrain")
        if self.safety_reward_terms:
            self._extra_term_groups = (self.foothold_reward_terms, self.safety_reward_terms)
            default_names = ("task", "terrain", "safety")
        self._n_heads = 1 + len(self._extra_term_groups)
        if group_names is None:
            self._group_names = default_names
        else:
            names = tuple(str(n) for n in group_names)
            if len(names) != int(self._n_heads):
                raise ValueError(
                    f"group_names length {len(names)} != n_heads {self._n_heads}"
                )
            if len(set(names)) != len(names):
                raise ValueError(f"group_names must be unique, got {names}")
            self._group_names = names
        self.balance_group_advantages = bool(balance_group_advantages)
        self.group_advantage_min_std = max(float(group_advantage_min_std), 0.0)
        self._group_rewards: torch.Tensor | None = None
        self._group_values: torch.Tensor | None = None
        self._group_returns: torch.Tensor | None = None
        self._group_advantages: torch.Tensor | None = None
        self._last_group_stats: dict[str, float] = {}

    def _iter_critic_parameters(self):
        yield from super()._iter_critic_parameters()
        foothold = getattr(self.policy, "foothold_critic", None)
        if foothold is not None:
            yield from foothold.parameters()
        safety = getattr(self.policy, "safety_critic", None)
        if safety is not None:
            yield from safety.parameters()

    def init_storage(self, *args, **kwargs):
        super().init_storage(*args, **kwargs)
        storage = self.storage
        t_steps = int(storage.num_transitions_per_env)
        n_envs = int(storage.num_envs)
        device = storage.device
        k = int(self._n_heads)
        self._group_rewards = torch.zeros(t_steps, n_envs, k, device=device)
        self._group_values = torch.zeros(t_steps, n_envs, k, device=device)
        self._group_returns = torch.zeros(t_steps, n_envs, k, device=device)
        self._group_advantages = torch.zeros(t_steps, n_envs, k, device=device)

    def process_env_step(self, rewards, dones, infos):
        extras = _extras_from_infos(infos, rewards, n_extra=len(self._extra_term_groups))
        r_task = rewards.reshape(-1) - extras.sum(dim=-1)
        groups = torch.cat((r_task.unsqueeze(-1), extras), dim=-1)
        critic_obs = self.transition.privileged_observations
        if critic_obs is None:
            critic_obs = self.transition.observations
        values = _stack_group_values(self.policy.evaluate_groups(critic_obs))
        if int(values.shape[-1]) != int(self._n_heads):
            raise RuntimeError(
                f"Grouped GAE expects {self._n_heads} critic heads, got {tuple(values.shape)}"
            )
        values = values.detach()
        if "time_outs" in infos:
            timeouts = infos["time_outs"].to(device=self.device, dtype=values.dtype).reshape(-1, 1)
            groups = groups + self.gamma * values * timeouts
        self._ensure_group_storage()
        step = int(self.storage.step)
        self._group_rewards[step] = groups
        self._group_values[step] = values
        self.transition.values = values.sum(dim=-1, keepdim=True)
        infos_no_timeout = dict(infos)
        infos_no_timeout.pop("time_outs", None)
        super().process_env_step(groups.sum(dim=-1), dones, infos_no_timeout)

    def compute_returns(self, last_critic_obs):
        self._ensure_group_storage()
        last_v = _stack_group_values(self.policy.evaluate_groups(last_critic_obs)).detach()
        dones = self.storage.dones
        advs = []
        rets = []
        for k in range(self._n_heads):
            adv, ret = gae_advantages_and_returns(
                self._group_rewards[..., k],
                self._group_values[..., k],
                last_v[..., k],
                dones,
                gamma=self.gamma,
                lam=self.lam,
            )
            advs.append(adv)
            rets.append(ret)
            self._group_returns[..., k] = ret.squeeze(-1)
        actor_advs = tuple(advs)
        if self.balance_group_advantages:
            actor_advs = standardize_group_advantages(
                *advs,
                min_std=self.group_advantage_min_std,
            )
        self._group_advantages = torch.cat(actor_advs, dim=-1)
        normalize = not self.normalize_advantage_per_mini_batch
        self.storage.advantages = combine_group_advantages(
            *actor_advs,
            normalize=normalize,
        )
        self.storage.returns = sum(rets)
        self.storage.values = (self._group_values.sum(dim=-1, keepdim=True)).detach()
        self._apply_tcrs_train_include_mask()
        with torch.no_grad():
            stats = {}
            for name, adv, ret in zip(self._group_names, advs, rets, strict=True):
                stats[f"adv_{name}_mean"] = float(adv.mean().item())
                stats[f"adv_{name}_std"] = float(adv.std().item())
                stats[f"ret_{name}_mean"] = float(ret.mean().item())
            for name, actor_adv in zip(
                self._group_names, actor_advs, strict=True
            ):
                stats[f"adv_actor_{name}_std"] = float(actor_adv.std().item())
            for i, left in enumerate(self._group_names):
                for j, right in enumerate(self._group_names[i + 1 :], start=i + 1):
                    a = advs[i].reshape(-1)
                    b = advs[j].reshape(-1)
                    ac = a - a.mean()
                    bc = b - b.mean()
                    denom = ac.norm() * bc.norm()
                    corr = (ac * bc).sum() / denom.clamp_min(1.0e-12)
                    stats[f"adv_corr_{left}_{right}"] = float(corr.item())
            # Keep the 2-head TB names so existing dashboards still plot.
            if "terrain" in self._group_names:
                stats["adv_foothold_std"] = stats["adv_terrain_std"]
                stats["ret_foothold_mean"] = stats["ret_terrain_mean"]
            # NOTE: these adv_* stats are computed before tcrs_train_include
            # masking (see PPO._apply_tcrs_train_include_mask).  When exclude
            # fraction is large, prefer future included-only group-adv TB.
            self._last_group_stats = stats

    def _minibatch_values(self) -> torch.Tensor:
        self._ensure_group_storage()
        return self._group_values

    def _minibatch_returns(self) -> torch.Tensor:
        self._ensure_group_storage()
        return self._group_returns

    def _minibatch_group_advantages(self) -> torch.Tensor:
        self._ensure_group_storage()
        if self._group_advantages is None:
            raise RuntimeError("Grouped actor advantages require compute_returns().")
        return self._group_advantages

    def _evaluate_for_update(self, critic_obs_batch, masks_batch, hidden_states):
        return _stack_group_values(
            self.policy.evaluate_groups(
                critic_obs_batch, masks=masks_batch, hidden_states=hidden_states
            )
        )

    def update(self):
        loss_dict = super().update()
        loss_dict.update(self._last_group_stats)
        return loss_dict

    def _ensure_group_storage(self) -> None:
        if self._group_rewards is None:
            raise RuntimeError("Grouped GAE buffers require init_storage().")


def _stack_group_values(heads) -> torch.Tensor:
    """Stack per-head values on the last dim. Keep ``(N, K)`` or ``(T, N, K)``."""
    if torch.is_tensor(heads):
        if heads.ndim == 1:
            return heads.unsqueeze(-1)
        return heads
    cols = []
    for h in heads:
        cols.append(h.unsqueeze(-1) if h.ndim == 1 else h)
    return torch.cat(cols, dim=-1)


def _extras_from_infos(infos: dict | None, rewards: torch.Tensor, *, n_extra: int) -> torch.Tensor:
    n = int(rewards.reshape(-1).shape[0])
    device = rewards.device
    dtype = rewards.dtype
    if n_extra <= 0:
        return torch.zeros(n, 0, device=device, dtype=dtype)
    grouped = None if infos is None else infos.get("grouped_rewards")
    if grouped is not None:
        extra = grouped.to(device=device, dtype=dtype).reshape(n, -1)
        if int(extra.shape[-1]) != n_extra:
            raise RuntimeError(
                f"grouped_rewards last dim {extra.shape[-1]} != n_extra {n_extra}"
            )
        return extra
    foothold = None if infos is None else infos.get("foothold_rewards")
    if foothold is None:
        return torch.zeros(n, n_extra, device=device, dtype=dtype)
    col = foothold.to(device=device, dtype=dtype).reshape(n, 1)
    if n_extra == 1:
        return col
    pad = torch.zeros(n, n_extra - 1, device=device, dtype=dtype)
    return torch.cat((col, pad), dim=-1)
