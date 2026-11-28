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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/utils/student_rollout_filter.py
# Description:
#     Online rollout quality filter for Student BC / DAgger.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Online rollout quality filter for Student BC / DAgger.

Emits a per-step keep mask. Hard terminal frames are dropped while earlier
pre-fall samples remain available for distillation. Optional sticky filters
can exclude stalls and large tracking errors.

``moderate_dev`` is retained for Teacher-quality monitoring on near-fall states
(not necessarily a reject reason when sticky drops are off).

Architectural note: reads Isaac Lab command/path state here (task MDP layer);
the DistillRunner is the only training bridge that calls it and forwards the
mask + features into ``rsl_rl`` BC storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class OnlineStudentRolloutFilterCfg:
    """Thresholds aligned with ``eval_teacher_general.py`` / ``metrics_core``."""

    enabled: bool = True
    # Eval defaults.
    stall_max_s: float = 1.0
    stall_speed_eps: float = 0.05
    stall_ref_speed_min: float = 0.15
    # Online step cuts (eval uses these soft signals only for diagnostics /
    # progress; we turn large deviations into sticky suffix drops).
    max_lag_m: float = 1.5
    max_lat_m: float = 0.60
    # Drop hard-terminal steps; keep timeouts (same as prior Student BC).
    drop_hard_terminate: bool = True
    drop_stall_tail: bool = True
    drop_lag_tail: bool = True
    drop_lat_tail: bool = True
    # Optional lookback after hard termination.
    hard_lookback_s: float = 0.0
    # Soft corridor below sticky cuts → ``moderate_dev`` for Teacher-quality logs.
    moderate_lag_m: float = 0.75
    moderate_lat_m: float = 0.30


class OnlineStudentRolloutFilter:
    """Stateful per-env masker for one control step of Teacher/Student rollouts."""

    def __init__(
        self,
        num_envs: int,
        *,
        dt: float,
        device: torch.device | str,
        cfg: OnlineStudentRolloutFilterCfg | None = None,
    ):
        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.cfg = cfg or OnlineStudentRolloutFilterCfg()

        z = lambda: torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        b = lambda: torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.prev_s_proj = z()
        self.prev_s_target = z()
        self.stall_run = z()
        self.sticky_stall = b()
        self.sticky_lag = b()
        self.sticky_lat = b()
        self._ready = False

        self._step_total = 0
        self._kept = 0
        self._drop_hard = 0
        self._drop_stall = 0
        self._drop_lag = 0
        self._drop_lat = 0
        self._timeout = 0

    def reset_stats(self) -> None:
        self._step_total = 0
        self._kept = 0
        self._drop_hard = 0
        self._drop_stall = 0
        self._drop_lag = 0
        self._drop_lat = 0
        self._timeout = 0

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear path / sticky state for ``env_ids`` (or all envs)."""
        if env_ids is None:
            ids = slice(None)
        else:
            if not torch.is_tensor(env_ids):
                env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            else:
                env_ids = env_ids.to(device=self.device, dtype=torch.long)
            if env_ids.numel() == 0:
                return
            ids = env_ids
        self.prev_s_proj[ids] = 0.0
        self.prev_s_target[ids] = 0.0
        self.stall_run[ids] = 0.0
        self.sticky_stall[ids] = False
        self.sticky_lag[ids] = False
        self.sticky_lat[ids] = False

    @torch.no_grad()
    def seed_from_command(self, cmd: Any, env_ids: torch.Tensor | None = None) -> None:
        """Initialize prev arc-lengths from current robot/ref geometry."""
        cmd.ensure_traj_buffers()
        if hasattr(cmd, "sync_traj_robot_history"):
            cmd.sync_traj_robot_history()
        robot_xy = cmd.robot.data.root_pos_w[:, :2]
        s_target = cmd.ref_path_target_arclength()
        s_proj, _ = cmd.project_robot_onto_ref_path(
            robot_xy,
            center_s=s_target,
            band_s=0.75,
        )
        if env_ids is None:
            self.prev_s_proj.copy_(s_proj)
            self.prev_s_target.copy_(s_target)
        else:
            self.prev_s_proj[env_ids] = s_proj[env_ids]
            self.prev_s_target[env_ids] = s_target[env_ids]
        self._ready = True

    @torch.no_grad()
    def compute_keep_mask(
        self,
        env: Any,
        dones: torch.Tensor,
        infos: dict | None,
    ) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
        """Return ``keep``, scalar stats, and per-env feature tensors.

        Features (for DAgger priority) are aligned with the pre-reset geometry
        for ``~done`` envs; done envs get zeros (Isaac may already have reset).

        Isaac Lab may have already reset terminated envs inside ``env.step``.
        Path geometry is therefore only trusted for ``~done`` envs (same pattern
        as ``EpisodeAccumulator.update`` in metrics_core).
        """
        cfg = self.cfg
        if not cfg.enabled:
            keep = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
            z = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
            feats = {
                "lag": z,
                "abs_lat": z,
                "moderate_dev": z,
                "timeout": z,
                "hard": z,
            }
            return keep, self._empty_stats(keep), feats

        base = env.unwrapped if hasattr(env, "unwrapped") else env
        cmd = base.command_manager.get_term("motion")
        if not self._ready:
            self.seed_from_command(cmd)

        dones_b = dones.view(-1).to(device=self.device, dtype=torch.bool)
        infos = infos or {}
        time_outs = infos.get("time_outs")
        if time_outs is None:
            timeout = torch.zeros_like(dones_b)
            hard = dones_b
        else:
            timeout = time_outs.view(-1).to(device=self.device, dtype=torch.bool)
            hard = dones_b & ~timeout

        # Path metrics on non-reset envs only.
        state_act = ~dones_b
        cmd.ensure_traj_buffers()
        if hasattr(cmd, "sync_traj_robot_history"):
            cmd.sync_traj_robot_history()
        robot_xy = cmd.robot.data.root_pos_w[:, :2]
        s_target = cmd.ref_path_target_arclength()
        s_proj, d_lat = cmd.project_robot_onto_ref_path(
            robot_xy,
            center_s=s_target,
            band_s=0.75,
        )
        ds_ref = (s_target - self.prev_s_target).clamp(min=0.0, max=0.5)
        lag = torch.relu(s_target - s_proj)
        abs_lat = d_lat.abs() if d_lat is not None else torch.zeros_like(lag)
        # Zero metrics on done envs (geometry untrustworthy after Isaac reset).
        lag = torch.where(state_act, lag, torch.zeros_like(lag))
        abs_lat = torch.where(state_act, abs_lat, torch.zeros_like(abs_lat))

        root_speed = torch.linalg.norm(cmd.robot.data.root_lin_vel_w[:, :2], dim=-1)
        ref_speed = ds_ref / max(self.dt, 1.0e-6)
        stall_now = (
            state_act
            & (root_speed < cfg.stall_speed_eps)
            & (ref_speed > cfg.stall_ref_speed_min)
        )
        self.stall_run = torch.where(
            stall_now, self.stall_run + self.dt, torch.zeros_like(self.stall_run)
        )
        crossed_stall = stall_now & (self.stall_run >= cfg.stall_max_s)

        if cfg.drop_stall_tail:
            self.sticky_stall = self.sticky_stall | crossed_stall
        if cfg.drop_lag_tail:
            self.sticky_lag = self.sticky_lag | (state_act & (lag > cfg.max_lag_m))
        if cfg.drop_lat_tail:
            self.sticky_lat = self.sticky_lat | (state_act & (abs_lat > cfg.max_lat_m))

        drop_hard = hard if cfg.drop_hard_terminate else torch.zeros_like(hard)
        false_b = torch.zeros_like(self.sticky_stall)
        drop_stall = self.sticky_stall if cfg.drop_stall_tail else false_b
        drop_lag = self.sticky_lag if cfg.drop_lag_tail else false_b
        drop_lat = self.sticky_lat if cfg.drop_lat_tail else false_b
        # Keep timeouts unless an earlier sticky quality cut already fired.
        keep = ~(drop_hard | drop_stall | drop_lag | drop_lat)

        # Recoverable corridor: deviation without sticky reject.
        moderate_dev = (
            state_act
            & keep
            & ((lag >= cfg.moderate_lag_m) | (abs_lat >= cfg.moderate_lat_m))
        ).to(dtype=torch.float)

        feats = {
            "lag": lag.detach(),
            "abs_lat": abs_lat.detach(),
            "moderate_dev": moderate_dev.detach(),
            "timeout": timeout.to(dtype=torch.float),
            "hard": hard.to(dtype=torch.float),
        }

        # Advance prev arcs for survivors; clear sticky on finished episodes.
        self.prev_s_proj = torch.where(state_act, s_proj, self.prev_s_proj)
        self.prev_s_target = torch.where(state_act, s_target, self.prev_s_target)
        done_ids = dones_b.nonzero(as_tuple=False).view(-1)
        if done_ids.numel() > 0:
            self.reset(done_ids)
            # Re-seed path prev on freshly reset envs so next step ds is sane.
            self.seed_from_command(cmd, done_ids)

        n = int(self.num_envs)
        self._step_total += n
        self._kept += int(keep.sum().item())
        self._drop_hard += int(drop_hard.sum().item())
        self._drop_stall += int((drop_stall & ~drop_hard).sum().item())
        self._drop_lag += int((drop_lag & ~drop_hard & ~drop_stall).sum().item())
        self._drop_lat += int(
            (drop_lat & ~drop_hard & ~drop_stall & ~drop_lag).sum().item()
        )
        self._timeout += int(timeout.sum().item())

        total = max(1, self._step_total)
        stats = {
            "valid_rollout_frac": float(self._kept) / float(total),
            "hard_terminate_frac": float(self._drop_hard) / float(total),
            "filter_drop_stall_frac": float(self._drop_stall) / float(total),
            "filter_drop_lag_frac": float(self._drop_lag) / float(total),
            "filter_drop_lat_frac": float(self._drop_lat) / float(total),
            "timeout_frac": float(self._timeout) / float(total),
            "valid_transitions": float(self._kept),
            "collected_transitions": float(self._step_total),
            "filter_moderate_dev_frac": float(moderate_dev.sum().item()) / float(n),
        }
        return keep, stats, feats

    def _empty_stats(self, keep: torch.Tensor) -> dict[str, float]:
        n = float(keep.numel())
        k = float(keep.sum().item())
        return {
            "valid_rollout_frac": k / max(n, 1.0),
            "hard_terminate_frac": 0.0,
            "filter_drop_stall_frac": 0.0,
            "filter_drop_lag_frac": 0.0,
            "filter_drop_lat_frac": 0.0,
            "timeout_frac": 0.0,
            "valid_transitions": k,
            "collected_transitions": n,
            "filter_moderate_dev_frac": 0.0,
        }

    def pop_iter_stats(self) -> dict[str, float]:
        """Return cumulative stats since last pop and zero counters."""
        total = max(1, self._step_total)
        stats = {
            "valid_rollout_frac": float(self._kept) / float(total),
            "hard_terminate_frac": float(self._drop_hard) / float(total),
            "filter_drop_stall_frac": float(self._drop_stall) / float(total),
            "filter_drop_lag_frac": float(self._drop_lag) / float(total),
            "filter_drop_lat_frac": float(self._drop_lat) / float(total),
            "timeout_frac": float(self._timeout) / float(total),
            "valid_transitions": float(self._kept),
            "collected_transitions": float(self._step_total),
        }
        self.reset_stats()
        return stats
