# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Grouped GAE(λ) for separate reward components.

GAE is linear in ``(r, V)``:

    GAE(r_l + r_f, V_l + V_f) = GAE(r_l, V_l) + GAE(r_f, V_f)

Each reward group has its own value estimate and return target.
"""

from __future__ import annotations

import torch


def gae_advantages_and_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    last_values: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized-time GAE matching ``RolloutStorage.compute_returns``.

    ``rewards/values/dones``: ``(T, N)`` or ``(T, N, 1)``.
    ``last_values``: ``(N,)`` or ``(N, 1)``.
    Returns advantages and returns with shape ``(T, N, 1)``.
    """
    rewards = _tn1(rewards)
    values = _tn1(values)
    dones = _tn1(dones)
    last_values = last_values.reshape(1, -1, 1) if last_values.ndim < 3 else last_values
    last_values = last_values.reshape(-1, 1)
    t_steps = int(rewards.shape[0])
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    for step in reversed(range(t_steps)):
        next_values = last_values if step == t_steps - 1 else values[step + 1]
        next_is_not_terminal = 1.0 - dones[step].float()
        delta = rewards[step] + next_is_not_terminal * gamma * next_values - values[step]
        gae = delta + next_is_not_terminal * gamma * lam * gae
        advantages[step] = gae
    returns = advantages + values
    return advantages, returns


def combine_group_advantages(
    *advantages: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """``A = sum_k A_k``, then optional rsl_rl-style mean/std normalize."""
    if not advantages:
        raise ValueError("combine_group_advantages needs at least one tensor.")
    combined = advantages[0]
    for adv in advantages[1:]:
        combined = combined + adv
    if normalize:
        combined = (combined - combined.mean()) / (combined.std() + 1e-8)
    return combined


def standardize_group_advantages(
    *advantages: torch.Tensor,
    min_std: float = 1.0e-6,
) -> tuple[torch.Tensor, ...]:
    """Center/scale each GAE head over one rollout.

    A head whose rollout standard deviation is non-finite or below
    ``min_std`` is returned as zeros.  This prevents an inactive event head
    from turning floating-point noise into a unit-variance actor objective.
    Critic returns and the original GAE tensors remain in native reward units.
    """
    if not advantages:
        raise ValueError("standardize_group_advantages needs at least one tensor.")
    threshold = max(float(min_std), 0.0)
    standardized = []
    for advantage in advantages:
        centered = advantage - advantage.mean()
        std = advantage.std()
        if not bool(torch.isfinite(std)) or float(std.item()) < threshold:
            standardized.append(torch.zeros_like(advantage))
        else:
            standardized.append(centered / std)
    return tuple(standardized)


def _tn1(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(-1)
    if x.ndim == 3:
        return x
    raise ValueError(f"expected (T, N) or (T, N, 1), got {tuple(x.shape)}")
