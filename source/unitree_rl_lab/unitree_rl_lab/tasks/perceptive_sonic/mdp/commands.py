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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/commands.py
# Description:
#     Terrain-aligned motion tracking and reference-contact sidecars.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Terrain-aligned motion tracking and reference-contact sidecars."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from gear_sonic.envs.manager_env.mdp.commands import TrackingCommand, TrackingCommandCfg
from gear_sonic.trl.utils.torch_transform import get_heading_q
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
)

from .utils.motion_geometry import (
    _rotate_xy,
    _yaw_from_quat_wxyz,
    sample_episode_horizon_start_frames,
)
from .utils.path_progress import project_xy_onto_path, reference_arclength_at_time
from .utils.reference_contact_events import (
    ReferenceContactEventCatalog,
    ReferenceContactEventTensorBatch,
)
from .utils.terrain_reset import (
    snap_command_root_z_to_terrain,
    snap_robot_feet_clearance_to_terrain,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Trajectory buffers for short-window + path-projection rewards.
_TRAJ_MAX_PATH_PTS = 512
_TRAJ_HIST_MAX = 32


class TerrainAdaptiveTrackingCommand(TrackingCommand):
    """TrackingCommand that reseats root Z onto the env terrain after each resample.

    Isaac Lab applies ``mode=reset`` events *before* ``command_manager.reset``, so
    z-snap cannot live in EventTerm; it must run at the end of ``_resample_command``.

    Also keeps an episode-aligned reference XY polyline + robot XY history for
    trajectory-level rewards (short window + path projection).
    """

    def __init__(
        self, cfg: TrackingCommandCfg, env, max_num_load_motions: int | None = None
    ):
        # Prefer the cfg cap. The SONIC parent otherwise uses
        # ``min(num_envs, 1024)``, which loads only 1 clip when ``num_envs=1``.
        if max_num_load_motions is None:
            max_num_load_motions = getattr(cfg, "max_num_load_motions", None)
        super().__init__(cfg, env, max_num_load_motions=max_num_load_motions)
        # RSI XY rebase state: spawn rewrite/anchor/origin happen only in
        # ``_resample_command`` → ``_finalize_reset_geometry``. Allocate before
        # family-batch reload so any early property read sees defined flags.
        self.rsi_xy_anchor = torch.zeros(
            self.num_envs, 2, device=self.device, dtype=torch.float32
        )
        self._rsi_xy_rebase_active = False
        self._refresh_reference_contact_event_batch()
        self._spawn_height_query = None
        self._traj_buf_ready = False
        self._traj_sync_step = -1
        self._path_prog_commit_step = -1
        self.motion_completed = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )

    def _sample_start_time_steps_for_current_motions(
        self, env_ids: Sequence[int]
    ) -> torch.Tensor:
        """Sample motion starts, optionally reserving one env episode of horizon.

        When ``sample_start_with_episode_horizon=True`` (train default)::

            H = min(T_clip, episode_length)   # usually 20 s @ control rate
            if T_clip > H:  t0 ~ U{0,...,T_clip-H}   → play [t0, t0+H]
            else:           t0 = 0                   → play [0, T_clip]

        Short clips still end via ``motion_time_out``; long clips hit the env
        ``time_out`` at ``episode_length_s`` then reset.  Takes precedence over
        ``start_from_first_frame`` (which alone always forced frame 0).
        """
        if not getattr(self.cfg, "sample_start_with_episode_horizon", False):
            return super()._sample_start_time_steps_for_current_motions(env_ids)
        env_ids_t = (
            env_ids
            if isinstance(env_ids, torch.Tensor)
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        env_ids_t = env_ids_t.to(device=self.device, dtype=torch.long)
        if env_ids_t.numel() == 0:
            return torch.zeros(0, device=self.device, dtype=torch.int32)
        # Eval/debug contracts stronger than the training horizon heuristic.
        if (
            self.cfg.sample_from_n_initial_frames is not None
            or self.cfg.sample_before_contact
        ):
            return super()._sample_start_time_steps_for_current_motions(env_ids_t)
        motion_ids = self.motion_ids[env_ids_t]
        totals = self.motion_lib.get_time_step_total(motion_ids).to(
            device=self.device, dtype=torch.long
        )
        horizon = int(max(getattr(self._env, "max_episode_length", 1), 1))
        starts = sample_episode_horizon_start_frames(totals, horizon)
        # Match motion_lib.sample_time_steps (.int()) so parent indexed assigns
        # do not hit Long↔Int RuntimeError.
        ref = getattr(self, "motion_start_time_steps", None)
        if torch.is_tensor(ref):
            return starts.to(dtype=ref.dtype)
        return starts.to(dtype=torch.int32)

    def _apply_episode_horizon_start_times(
        self, env_ids: Sequence[int] | torch.Tensor
    ) -> None:
        """Overwrite ``motion_start_time_steps`` and rewrite robot RSI to match.

        Only call from ``_resample_command`` (or forced resample inside it) while
        ``_rsi_xy_rebase_active`` is False. Parent usually wrote frame-0 RSI;
        after horizon sets long-clip ``t0``, robot root/joints must match that
        frame **before** ``_finalize_reset_geometry`` caches ``rsi_xy_anchor``
        and subtracts it — otherwise spawn drifts to
        ``origin + motion_xy(0) − motion_xy(t0)``.

        Family-batch reload must **not** call this: it only refreshes motion
        buffers; Teacher/Student runners always ``env.reset()`` afterward.
        """
        if not getattr(self.cfg, "sample_start_with_episode_horizon", False):
            return
        env_ids_t = self._env_ids_to_tensor(env_ids)
        if env_ids_t.numel() == 0:
            return
        self.motion_start_time_steps[env_ids_t] = (
            self._sample_start_time_steps_for_current_motions(env_ids_t)
        )
        if hasattr(self, "time_steps"):
            self.time_steps[env_ids_t] = 0
        self._reload_robot_rsi_state_from_starts(env_ids_t)

    def _reload_robot_rsi_state_from_starts(self, env_ids: torch.Tensor) -> None:
        """Write root+joints from current ``motion_start_time_steps`` (rebase off).

        Uses raw ``TrackingCommand`` getters so RSI rebasing does not run
        while ``_rsi_xy_rebase_active`` is False during reset.
        """
        env_ids = self._env_ids_to_tensor(env_ids)
        if env_ids.numel() == 0:
            return
        if self._rsi_xy_rebase_active:
            raise RuntimeError(
                "_reload_robot_rsi_state_from_starts requires rebase inactive "
                "(call before _finalize_reset_geometry enables rsi_xy_rebase)"
            )
        # Raw motion-local + env_origins at the (possibly mid-clip) RSI frame.
        root_pos = TrackingCommand.body_pos_w.fget(self)[env_ids, 0].clone()
        root_ori = TrackingCommand.body_quat_w.fget(self)[env_ids, 0].clone()
        root_lin_vel = TrackingCommand.body_lin_vel_w.fget(self)[env_ids, 0].clone()
        root_ang_vel = TrackingCommand.body_ang_vel_w.fget(self)[env_ids, 0].clone()
        if not self.is_evaluating:
            range_list = [
                self.cfg.pose_range.get(key, (0.0, 0.0))
                for key in ["x", "y", "z", "roll", "pitch", "yaw"]
            ]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(
                ranges[:, 0], ranges[:, 1], (env_ids.numel(), 6), device=self.device
            )
            root_pos = root_pos + rand_samples[:, 0:3]
            init_z = float(getattr(self.cfg, "init_z_offset", 0.0) or 0.0)
            if init_z != 0.0:
                root_pos = root_pos.clone()
                root_pos[:, 2] = root_pos[:, 2] + init_z
            orientations_delta = quat_from_euler_xyz(
                rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
            )
            root_ori = quat_mul(orientations_delta, root_ori)
            range_list = [
                self.cfg.velocity_range.get(key, (0.0, 0.0))
                for key in ["x", "y", "z", "roll", "pitch", "yaw"]
            ]
            ranges = torch.tensor(range_list, device=self.device)
            rand_samples = sample_uniform(
                ranges[:, 0], ranges[:, 1], (env_ids.numel(), 6), device=self.device
            )
            root_lin_vel = root_lin_vel + rand_samples[:, :3]
            root_ang_vel = root_ang_vel + rand_samples[:, 3:]

        joint_pos = TrackingCommand.joint_pos.fget(self)[env_ids].clone()
        joint_vel = TrackingCommand.joint_vel.fget(self)[env_ids].clone()
        if getattr(self, "has_dof_mismatch", False):
            full_pos = torch.zeros(
                env_ids.numel(),
                int(self.robot_num_dof),
                dtype=torch.float32,
                device=self.device,
            )
            full_vel = torch.zeros_like(full_pos)
            full_pos[:, self.body_joint_indices] = joint_pos
            full_vel[:, self.body_joint_indices] = joint_vel
            if (
                hasattr(self, "extra_joint_indices")
                and len(self.extra_joint_indices) > 0
            ):
                full_pos[:, self.extra_joint_indices] = self.extra_default_positions
                full_vel[:, self.extra_joint_indices] = self.extra_default_velocities
            joint_pos, joint_vel = full_pos, full_vel
        if not self.is_evaluating:
            body = joint_pos
            if getattr(self, "has_dof_mismatch", False):
                body = joint_pos[:, self.body_joint_indices]
                body = body + sample_uniform(
                    *self.cfg.joint_position_range, body.shape, body.device
                )
                joint_pos = joint_pos.clone()
                joint_pos[:, self.body_joint_indices] = body
                body_v = joint_vel[:, self.body_joint_indices]
                body_v = body_v + sample_uniform(
                    *self.cfg.joint_velocity_range, body_v.shape, body_v.device
                )
                joint_vel = joint_vel.clone()
                joint_vel[:, self.body_joint_indices] = body_v
            else:
                joint_pos = joint_pos + sample_uniform(
                    *self.cfg.joint_position_range, joint_pos.shape, joint_pos.device
                )
                joint_vel = joint_vel + sample_uniform(
                    *self.cfg.joint_velocity_range, joint_vel.shape, joint_vel.device
                )
        soft = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, soft[:, :, 0], soft[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1),
            env_ids=env_ids,
        )
        self._env.scene.write_data_to_sim()
        self._env.sim.forward()
        if hasattr(self, "running_ref_root_height"):
            # Parent sets this from anchor_pos_w after its write; keep coherent.
            self.running_ref_root_height[env_ids] = TrackingCommand.anchor_pos_w.fget(
                self
            )[env_ids, 2]

    def _update_running_height_and_height_map(self) -> None:
        """Mirror the SONIC parent's non-resampling command update."""
        ema_alpha = 0.1
        self.running_ref_root_height = (
            ema_alpha * self.anchor_pos_w[:, 2]
            + (1 - ema_alpha) * self.running_ref_root_height
        )
        if not self.cfg.use_height_map:
            return
        root_pos_w = self.robot.data.root_pos_w
        root_quat_w = self.robot.data.root_quat_w
        ray_starts_w = root_pos_w.unsqueeze(1).expand(-1, self.num_rays, -1)
        root_quat_expanded = (
            get_heading_q(root_quat_w).unsqueeze(1).expand(-1, self.num_rays, -1)
        )
        ray_dirs_w = quat_apply(root_quat_expanded, self.ray_dirs_local)
        scan_dot_pos_w, _ = self.height_map.raycast_fused(
            self.object_root_pos,
            self.object_root_quat,
            ray_starts_w,
            ray_dirs_w,
            n_mesh_per_cam=self.num_mesh_per_cam,
            mesh_ids_flattened=self.mesh_ids,
            cam_ids_flattened=self.cam_ids,
            min_dist=0.0,
            max_dist=self.cfg.height_map_max_dist,
        )
        denom = torch.clamp_min(ray_starts_w[:, :, 2] - scan_dot_pos_w[:, :, 2], 1e-8)
        scale = torch.clamp(ray_starts_w[:, :, 2] / denom, max=1.0)
        self.scan_dot_pos_w[:] = (
            ray_starts_w + (scan_dot_pos_w - ray_starts_w) * scale.unsqueeze(-1)
        ).view(self.num_envs, self.num_rays_x, self.num_rays_y, 3)

    def _update_command(self):
        total_steps = self.motion_lib.get_time_step_total(self.motion_ids)
        next_abs = self.motion_start_time_steps + self.time_steps + 1
        self.motion_completed = next_abs >= total_steps
        self.time_steps += 1
        max_relative = (total_steps - 1 - self.motion_start_time_steps).clamp_min(0)
        self.time_steps = torch.minimum(self.time_steps, max_relative)
        self._update_running_height_and_height_map()

    def resample_family_weighted_motion_batch(
        self, max_num_seqs: int | None = None
    ) -> bool:
        """Reload a uniform GPU motion subset and its sidecar labels."""
        loaded = self.motion_lib.load_motions_for_training(max_num_seqs=max_num_seqs)
        if loaded:
            self._refresh_reference_contact_event_batch()
            self._reset_contact_event_reward_caches()
        return bool(loaded)

    def _resolve_reference_contact_manifest(self) -> Path | None:
        configured = getattr(self.cfg, "reference_contact_events_manifest", None)
        if configured is None:
            return None
        if str(configured) != "auto":
            return Path(str(configured)).expanduser().resolve()
        motion_file = getattr(
            getattr(self.motion_lib, "m_cfg", None), "motion_file", None
        )
        roots = motion_file if isinstance(motion_file, (list, tuple)) else [motion_file]
        candidates = [
            Path(str(root)).expanduser().resolve()
            / "reference_contact_events_manifest_v1.json"
            for root in roots
            if root is not None
        ]
        existing = [path for path in candidates if path.is_file()]
        if len(existing) != 1:
            raise FileNotFoundError(
                "FootholdActual v4 requires exactly one motion root with "
                "reference_contact_events_manifest_v1.json; "
                f"searched={candidates}"
            )
        return existing[0]

    def _refresh_reference_contact_event_batch(self) -> None:
        """Load sidecars for the active MotionLib subset after every batch reload.

        Next-phase hook (not wired yet): after this refresh, call
        ``_refresh_contact_keyframe_repair_batch`` using
        ``mdp.contact_keyframe_repair.repair_loaded_motion_batch`` with an
        ``IsaacMeshHeightQuery`` over the live training terrain. See
        ``docs/contact_keyframe_repair.md``.
        """
        manifest = self._resolve_reference_contact_manifest()
        if manifest is None:
            self.reference_contact_events = None
            return
        keys = [str(key) for key in self.motion_lib.curr_motion_keys]
        existing = getattr(self, "reference_contact_events", None)
        if (
            isinstance(existing, ReferenceContactEventTensorBatch)
            and existing.catalog_keys == tuple(keys)
            and getattr(self, "_reference_contact_manifest_path", None) == manifest
        ):
            return
        motion_ids = torch.arange(len(keys), device=self.device, dtype=torch.long)
        frames = (
            self.motion_lib.get_time_step_total(motion_ids)
            .detach()
            .to(device="cpu", dtype=torch.long)
            .tolist()
        )
        catalog = ReferenceContactEventCatalog(manifest)
        self.reference_contact_events = ReferenceContactEventTensorBatch(
            catalog,
            keys,
            expected_frames=frames,
            device=self.device,
        )
        self._reference_contact_manifest_path = manifest
        print(
            "[ReferenceContactEvents] loaded "
            f"{len(keys)} motions, {self.reference_contact_events.event_foot.numel()} "
            f"flight events from {manifest}"
        )

    def _env_ids_to_tensor(self, env_ids) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)[
                env_ids
            ]
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long).flatten()
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()

    def _reset_contact_event_reward_caches(
        self, env_ids: torch.Tensor | None = None
    ) -> None:
        """Clear env-side reward state that is tied to the current motion episode.

        Contact-event foothold rewards latch world-space targets from the active
        motion/terrain pair.  Those targets are invalid after any normal motion
        reset or GPU motion-subset reload, so the command reset path owns the
        explicit cache invalidation.  Keep this generic to avoid importing
        reward classes into the command module.
        """
        if env_ids is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            env_ids_t = self._env_ids_to_tensor(env_ids)
            if env_ids_t.numel() == 0:
                return
            mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            mask[env_ids_t] = True
        for name in (
            "_foothold_actual_target_state",
            "_foothold_actual_v4_target_state",
        ):
            state = getattr(self._env, name, None)
            reset = getattr(state, "reset", None)
            if callable(reset):
                reset(mask)
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.rewards import (
            reset_sidecar_contact_reward_state,
        )

        if env_ids is None:
            reset_sidecar_contact_reward_state(self._env, None)
        else:
            reset_sidecar_contact_reward_state(self._env, env_ids_t)
        # Clearance geometry is derived from the latched world-space target.
        # Drop it even for a partial reset: it is only a per-step cache and is
        # cheap to rebuild, while retaining it across an administrative reset
        # could expose a stale motion/terrain pair within the same sim step.
        if hasattr(self._env, "_foothold_actual_clearance_cache"):
            delattr(self._env, "_foothold_actual_clearance_cache")
        if hasattr(self._env, "_foothold_actual_v4_clearance_cache"):
            delattr(self._env, "_foothold_actual_v4_clearance_cache")

    def ensure_traj_buffers(self) -> None:
        if self._traj_buf_ready:
            return
        n = self.num_envs
        device = self.device
        self.traj_ref_xy = torch.zeros(n, _TRAJ_MAX_PATH_PTS, 2, device=device)
        self.traj_ref_cumlen = torch.zeros(n, _TRAJ_MAX_PATH_PTS, device=device)
        self.traj_ref_n_pts = torch.zeros(n, device=device, dtype=torch.long)
        self.traj_ref_rel_idx = torch.zeros(
            n, _TRAJ_MAX_PATH_PTS, device=device, dtype=torch.long
        )
        self.traj_robot_xy_hist = torch.zeros(n, _TRAJ_HIST_MAX, 2, device=device)
        self.traj_robot_hist_len = torch.zeros(n, device=device, dtype=torch.long)
        # Previous arc lengths for path-progress reward.
        self.traj_s_proj_prev = torch.zeros(n, device=device)
        self.traj_s_target_prev = torch.zeros(n, device=device)
        self._traj_buf_ready = True

    def _reset_robot_hist(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.traj_robot_xy_hist[env_ids] = 0.0
        self.traj_robot_hist_len[env_ids] = 0

    def commit_path_progress_state(
        self, s_proj: torch.Tensor, s_target: torch.Tensor
    ) -> None:
        """Store arc lengths for next-step Δs (idempotent within one env step)."""
        self.ensure_traj_buffers()
        counter = getattr(self._env, "common_step_counter", None)
        tag = int(counter) if counter is not None else int(self.time_steps.sum().item())
        if tag == self._path_prog_commit_step:
            return
        self._path_prog_commit_step = tag
        self.traj_s_proj_prev[:] = s_proj
        self.traj_s_target_prev[:] = s_target

    def _rebuild_aligned_ref_paths(self, env_ids: torch.Tensor) -> None:
        """Fetch ref anchor XY, translate+yaw-align onto robot pose at episode start."""
        if env_ids.numel() == 0:
            return
        self.ensure_traj_buffers()
        n = env_ids.numel()
        mids = self.motion_ids[env_ids]
        starts = self.motion_start_time_steps[env_ids]
        totals = self.motion_lib.get_time_step_total(mids)
        remaining = (totals - starts).clamp(min=1)
        n_pts = remaining.clamp(max=_TRAJ_MAX_PATH_PTS)

        rel = torch.zeros(n, _TRAJ_MAX_PATH_PTS, device=self.device, dtype=torch.long)
        # Vectorized linspace for long clips; arange for short.
        short = remaining <= _TRAJ_MAX_PATH_PTS
        if bool(short.any()):
            ar = torch.arange(_TRAJ_MAX_PATH_PTS, device=self.device, dtype=torch.long)
            rel[short] = ar.unsqueeze(0).expand(int(short.sum().item()), -1)
        long = ~short
        if bool(long.any()):
            # [0, rem-1] uniform over Tmax slots; only first n_pts(=Tmax) used
            rem_long = remaining[long].float()
            u = torch.linspace(0.0, 1.0, _TRAJ_MAX_PATH_PTS, device=self.device)
            rel[long] = (u.unsqueeze(0) * (rem_long - 1.0).unsqueeze(1)).round().long()

        abs_steps = starts.unsqueeze(1) + rel
        max_abs = (totals - 1).unsqueeze(1).clamp(min=0)
        abs_steps = torch.minimum(abs_steps, max_abs)
        flat_ids = mids.unsqueeze(1).expand(-1, _TRAJ_MAX_PATH_PTS).reshape(-1)
        flat_steps = abs_steps.reshape(-1)
        pos = self.motion_lib.get_body_pos_w(flat_ids, flat_steps)[
            :, self.motion_anchor_body_index, :2
        ].view(n, _TRAJ_MAX_PATH_PTS, 2)
        pos = pos + self._env.scene.env_origins[env_ids, :2].unsqueeze(1)
        if self._rsi_xy_rebase_active and self._rsi_xy_rebase_enabled():
            pos = pos - self.rsi_xy_anchor[env_ids].unsqueeze(1)

        robot_xy0 = self.robot_anchor_pos_w[env_ids, :2]
        robot_yaw = _yaw_from_quat_wxyz(self.robot_anchor_quat_w[env_ids])
        ref0 = pos[:, 0, :]
        look_i = (n_pts - 1).clamp(min=0, max=5)
        ref1 = pos[torch.arange(n, device=self.device), look_i]
        seg = ref1 - ref0
        seg_len = torch.linalg.norm(seg, dim=-1)
        ref_yaw = torch.atan2(seg[:, 1], seg[:, 0])
        dyaw = torch.where(
            seg_len > 0.05, robot_yaw - ref_yaw, torch.zeros_like(robot_yaw)
        )

        centered = pos - ref0.unsqueeze(1)
        aligned = _rotate_xy(centered, dyaw.view(n, 1)) + robot_xy0.unsqueeze(1)

        # Pad unused slots with last valid point.
        idx_all = torch.arange(_TRAJ_MAX_PATH_PTS, device=self.device).unsqueeze(0)
        last_pt = aligned[
            torch.arange(n, device=self.device), (n_pts - 1).clamp(min=0)
        ].unsqueeze(1)
        aligned = torch.where(
            (idx_all < n_pts.unsqueeze(1)).unsqueeze(-1), aligned, last_pt
        )

        d = torch.linalg.norm(aligned[:, 1:] - aligned[:, :-1], dim=-1)
        cum = torch.zeros(
            n, _TRAJ_MAX_PATH_PTS, device=self.device, dtype=aligned.dtype
        )
        cum[:, 1:] = torch.cumsum(d, dim=-1)
        last_c = cum[
            torch.arange(n, device=self.device), (n_pts - 1).clamp(min=0)
        ].unsqueeze(1)
        cum = torch.where(idx_all < n_pts.unsqueeze(1), cum, last_c.expand_as(cum))

        self.traj_ref_xy[env_ids] = aligned
        self.traj_ref_cumlen[env_ids] = cum
        self.traj_ref_n_pts[env_ids] = n_pts
        self.traj_ref_rel_idx[env_ids] = rel

    def sync_traj_robot_history(self) -> None:
        """Append current robot XY once per physics step."""
        self.ensure_traj_buffers()
        counter = getattr(self._env, "common_step_counter", None)
        tag = int(counter) if counter is not None else int(self.time_steps.sum().item())
        if tag == self._traj_sync_step:
            return
        self._traj_sync_step = tag

        xy = self.robot_anchor_pos_w[:, :2]
        full = self.traj_robot_hist_len >= _TRAJ_HIST_MAX
        if bool(full.any()):
            self.traj_robot_xy_hist[full, :-1] = self.traj_robot_xy_hist[
                full, 1:
            ].clone()
            self.traj_robot_xy_hist[full, -1] = xy[full]
        not_full = ~full
        if bool(not_full.any()):
            envs = torch.where(not_full)[0]
            idx = self.traj_robot_hist_len[not_full]
            self.traj_robot_xy_hist[envs, idx] = xy[not_full]
            self.traj_robot_hist_len[not_full] = idx + 1

    def project_robot_onto_ref_path(
        self,
        robot_xy: torch.Tensor,
        *,
        center_s: torch.Tensor | None = None,
        band_s: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return projected arclength and lateral distance on the reference path."""
        self.ensure_traj_buffers()
        return project_xy_onto_path(
            robot_xy,
            self.traj_ref_xy,
            self.traj_ref_cumlen,
            self.traj_ref_n_pts,
            center_s=center_s,
            band_s=band_s,
        )

    def ref_path_target_arclength(self) -> torch.Tensor:
        """Arclength the reference has covered by the current motion frame."""
        self.ensure_traj_buffers()
        return reference_arclength_at_time(
            self.time_steps,
            self.traj_ref_rel_idx,
            self.traj_ref_n_pts,
            self.traj_ref_cumlen,
        )

    def _reseed_default_pose_for_zero_dof_carriers(
        self, env_ids: torch.Tensor
    ) -> torch.Tensor:
        """If motion ``dof≈0`` (ACCAD SMPL carrier), seed gear_sonic default standing.

        Absolute zero joints are *not* the SONIC standing pose (``a≈0`` means
        ``q = default``). Writing zeros twists frozen SONIC proprio / g1_dyn.

        The caller checks foot clearance after any reseed.
        """
        if env_ids.numel() == 0:
            return torch.zeros(0, device=self.device, dtype=torch.bool)
        ref = self.joint_pos[env_ids]
        carrier = ref.abs().amax(dim=-1) < 1.0e-5
        if not bool(carrier.any()):
            return carrier
        ids = env_ids[carrier]
        default = self.robot.data.default_joint_pos[ids].clone()
        vel = torch.zeros_like(default)
        self.robot.write_joint_state_to_sim(default, vel, env_ids=ids)
        return carrier

    def _rsi_xy_rebase_enabled(self) -> bool:
        return bool(getattr(self.cfg, "rebase_rsi_xy_to_env_origin", True))

    def _apply_rsi_xy_rebase(self, pos: torch.Tensor) -> torch.Tensor:
        """Subtract per-env RSI motion-local XY from a world-frame position tensor.

        ``pos`` leading dim is ``num_envs``; trailing dim is XYZ.
        """
        if not self._rsi_xy_rebase_active or not self._rsi_xy_rebase_enabled():
            return pos
        out = pos.clone()
        anchor = self.rsi_xy_anchor
        # Broadcast (N, 2) → (N, 1, …, 2) to match body / future axes.
        while anchor.ndim < out.ndim:
            anchor = anchor.unsqueeze(1)
        out[..., 0] = out[..., 0] - anchor[..., 0]
        out[..., 1] = out[..., 1] - anchor[..., 1]
        return out

    def _update_rsi_xy_anchor(self, env_ids: torch.Tensor) -> None:
        """Cache motion-local root XY at the current RSI frame for ``env_ids``."""
        if env_ids.numel() == 0 or not self._rsi_xy_rebase_enabled():
            return
        steps = self.motion_start_time_steps[env_ids].to(dtype=torch.long)
        root_xy = self.motion_lib.get_body_pos_w(self.motion_ids[env_ids], steps)[
            :, 0, :2
        ]
        self.rsi_xy_anchor[env_ids] = root_xy.to(dtype=self.rsi_xy_anchor.dtype)

    def _rebase_robot_root_xy_to_env_origin(self, env_ids: torch.Tensor) -> None:
        """Move robot root XY onto the subterrain origin, preserving pose noise.

        Contract: robot was written at ``env_origins + motion_xy(start) + noise``
        and ``rsi_xy_anchor = motion_xy(start)`` for the **same** ``start``.
        Then ``robot_xy − anchor → origins + noise``.  Mid-clip horizon starts
        must rewrite RSI via ``_reload_robot_rsi_state_from_starts`` before this
        runs; otherwise a frame-0 write minus mid-clip anchor drifts mid-tile.
        """
        if env_ids.numel() == 0 or not self._rsi_xy_rebase_enabled():
            return
        # Parent write used motion_local + env_origins (+ pose_range). Subtract
        # the motion-local RSI XY so the robot sits on the cell origin while
        # keeping any small pose_range noise already applied by the parent.
        root_state = self.robot.data.root_state_w[env_ids].clone()
        root_state[:, :2] = root_state[:, :2] - self.rsi_xy_anchor[env_ids]
        if self.is_evaluating:
            root_state[:, :2] = self._env.scene.env_origins[env_ids, :2]
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    def _refresh_body_relative_buffers(self, env_ids: torch.Tensor) -> None:
        """Recompute GEAR ``body_pos_relative_w`` after robot XY rebase.

        Parent ``_resample_command`` fills these buffers *before* our rebase,
        using the mid-tile robot pose. Refresh so relative tracking / snapshots
        stay consistent with the origin-aligned robot and rebased ``body_pos_w``.
        """
        if env_ids.numel() == 0:
            return
        n_bodies = len(self.cfg.body_names)
        anchor_pos = self.anchor_pos_w[env_ids, None, :].repeat(1, n_bodies, 1)
        anchor_quat = self.anchor_quat_w[env_ids, None, :].repeat(1, n_bodies, 1)
        robot_anchor = self.robot_anchor_pos_w[env_ids, None, :].repeat(1, n_bodies, 1)
        robot_quat = self.robot_anchor_quat_w[env_ids, None, :].repeat(1, n_bodies, 1)
        delta_pos = robot_anchor.clone()
        delta_pos[..., 2] = anchor_pos[..., 2]
        delta_ori = get_heading_q(quat_mul(robot_quat, quat_inv(anchor_quat)))
        self.body_quat_relative_w[env_ids] = quat_mul(
            delta_ori, self.body_quat_w[env_ids]
        )
        self.body_pos_relative_w[env_ids] = delta_pos + quat_apply(
            delta_ori, self.body_pos_w[env_ids] - anchor_pos
        )

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._apply_rsi_xy_rebase(TrackingCommand.body_pos_w.fget(self))

    @property
    def body_pos_w_multi_future(self) -> torch.Tensor:
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, -1, 3)
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, None, :]
        return self._apply_rsi_xy_rebase(body_pos_w_env).reshape(self.num_envs, -1)

    @property
    def body_pos_dif_w(self) -> torch.Tensor:
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, :]
        body_pos_w_env = self._apply_rsi_xy_rebase(body_pos_w_env)
        return body_pos_w_env - self.robot_body_pos_w

    @property
    def body_pos_dif_w_multi_future(self) -> torch.Tensor:
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, -1, 3)
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, None, :]
        body_pos_w_env = self._apply_rsi_xy_rebase(body_pos_w_env)
        return (body_pos_w_env - self.robot_body_pos_w[:, None, :, :]).reshape(
            self.num_envs, -1
        )

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self._apply_rsi_xy_rebase(TrackingCommand.anchor_pos_w.fget(self))

    @property
    def anchor_pos_w_multi_future(self) -> torch.Tensor:
        anchor_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        )[:, self.motion_anchor_body_index].view(
            self.num_envs, self.num_future_frames, -1
        )
        anchor_pos_w_env = anchor_pos_w + self._env.scene.env_origins[:, None, :]
        return self._apply_rsi_xy_rebase(anchor_pos_w_env).reshape(self.num_envs, -1)

    @property
    def reward_point_body_pos_w(self) -> torch.Tensor:
        return self._apply_rsi_xy_rebase(
            TrackingCommand.reward_point_body_pos_w.fget(self)
        )

    @property
    def vr_3point_body_pos_w(self) -> torch.Tensor:
        return self._apply_rsi_xy_rebase(
            TrackingCommand.vr_3point_body_pos_w.fget(self)
        )

    @property
    def vr_3point_body_pos_w_multi_future(self) -> torch.Tensor:
        vr_3point_original = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        )[:, self.vr_3point_body_indices_motion].view(
            self.num_envs, self.num_future_frames, len(self.cfg.vr_3point_body), -1
        )
        vr_3point_offset_extend = self.vr_3point_body_offsets.unsqueeze(1).repeat(
            1, self.num_future_frames, 1, 1
        )
        vr_3point_pos_w = (
            vr_3point_original
            + quat_apply(
                self.vr_3point_body_quat_w_multi_future, vr_3point_offset_extend
            )
            + self._env.scene.env_origins[:, None, None, :]
        )
        return self._apply_rsi_xy_rebase(vr_3point_pos_w)

    # ------------------------------------------------------------------
    # Reference-facing root features
    # ------------------------------------------------------------------
    # Root positions use the RSI-rebased anchor. Orientations follow the
    # reference motion unchanged.
    def _canonical_future_root_quat_w(self) -> torch.Tensor:
        return self.anchor_quat_w_multi_future.view(
            self.num_envs, self.num_future_frames, 4
        )

    @property
    def root_quat_multi_future(self) -> torch.Tensor:
        return self._canonical_future_root_quat_w().reshape(self.num_envs, -1)

    @property
    def root_pos_multi_future(self) -> torch.Tensor:
        return self.anchor_pos_w_multi_future.view(
            self.num_envs, self.num_future_frames, 3
        ).reshape(self.num_envs, -1)

    @property
    def root_rot_dif_l(self) -> torch.Tensor:
        root_rot_dif = quat_mul(quat_inv(self.robot_anchor_quat_w), self.anchor_quat_w)
        return matrix_from_quat(root_rot_dif)[..., :2].reshape(self.num_envs, -1)

    @property
    def root_rot_dif_l_multi_future(self) -> torch.Tensor:
        ref = self._canonical_future_root_quat_w()
        robot = self.robot_anchor_quat_w[:, None, :].expand_as(ref)
        root_rot_dif = quat_mul(quat_inv(robot), ref)
        return matrix_from_quat(root_rot_dif)[..., :2].reshape(self.num_envs, -1)

    @property
    def root_rot_dif_heading_multi_future(self) -> torch.Tensor:
        ref = self._canonical_future_root_quat_w()
        heading_inv = quat_inv(get_heading_q(self.robot_anchor_quat_w))[:, None, :]
        root_rot_dif = quat_mul(heading_inv.expand_as(ref), ref)
        return matrix_from_quat(root_rot_dif)[..., :2].reshape(self.num_envs, -1)

    @property
    def heading_diff_robot_ref(self) -> torch.Tensor:
        ref_first_heading = get_heading_q(self._canonical_future_root_quat_w()[:, 0, :])
        heading_diff = quat_mul(
            quat_inv(get_heading_q(self.robot_anchor_quat_w)), ref_first_heading
        )
        return matrix_from_quat(heading_diff)[..., :2].reshape(self.num_envs, -1)

    @property
    def root_rot_w_multi_future(self) -> torch.Tensor:
        return matrix_from_quat(self._canonical_future_root_quat_w())[..., :2].reshape(
            self.num_envs, -1
        )

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids_t = self._env_ids_to_tensor(env_ids)
        height = getattr(self, "running_ref_root_height", None)
        if torch.is_tensor(height) and height.is_inference():
            self.running_ref_root_height = height.clone()
        self._rsi_xy_rebase_active = False
        if env_ids_t.numel() > 0:
            super()._resample_command(env_ids_t)
            self._apply_episode_horizon_start_times(env_ids_t)
            self.motion_completed[env_ids_t] = False
        self._finalize_reset_geometry(env_ids_t)

    def _finalize_reset_geometry(self, env_ids: torch.Tensor) -> None:
        """Snap Z / path / robot-hist baselines after raw motion resample.

        Must complete before TCRS repair; never call after repaired RSI.
        """
        if env_ids.numel() == 0:
            return
        # 1) Rebase RSI XY onto the subterrain origin (robot + world refs).
        self._update_rsi_xy_anchor(env_ids)
        self._rebase_robot_root_xy_to_env_origin(env_ids)
        if self._rsi_xy_rebase_enabled():
            self._rsi_xy_rebase_active = True
        # Parent filled relative buffers before rebase; refresh with origin pose.
        self._refresh_body_relative_buffers(env_ids)
        # 2) Mesh-aware Z snap at the (now origin-aligned) XY.
        snap_command_root_z_to_terrain(self, env_ids)
        carrier_mask = self._reseed_default_pose_for_zero_dof_carriers(env_ids)
        # The reference-foot Z offset need not match the articulated robot's
        # current feet. Resolve actual foot FK before the final spawn height.
        self._env.scene.write_data_to_sim()
        self._env.sim.forward()
        if bool(carrier_mask.any()):
            snap_robot_feet_clearance_to_terrain(self, env_ids[carrier_mask])
        ordinary_ids = env_ids[~carrier_mask]
        if ordinary_ids.numel() > 0:
            snap_robot_feet_clearance_to_terrain(self, ordinary_ids, minimum_only=True)
        if not hasattr(self, "reference_anchor_z_offset"):
            self.reference_anchor_z_offset = torch.zeros(
                self.num_envs, device=self.device, dtype=self.robot_anchor_pos_w.dtype
            )
        elif self.reference_anchor_z_offset.is_inference():
            self.reference_anchor_z_offset = self.reference_anchor_z_offset.clone()
        self.reference_anchor_z_offset[env_ids] = (
            self.robot_anchor_pos_w[env_ids, 2] - self.anchor_pos_w[env_ids, 2]
        ).detach()
        self.ensure_traj_buffers()
        self._rebuild_aligned_ref_paths(env_ids)
        self._reset_robot_hist(env_ids)
        self.traj_robot_xy_hist[env_ids, 0] = self.robot_anchor_pos_w[env_ids, :2]
        self.traj_robot_hist_len[env_ids] = 1
        s0_all, _ = self.project_robot_onto_ref_path(self.robot_anchor_pos_w[:, :2])
        st_all = self.ref_path_target_arclength()
        self.traj_s_proj_prev[env_ids] = s0_all[env_ids]
        self.traj_s_target_prev[env_ids] = st_all[env_ids]
        self._reset_contact_event_reward_caches(env_ids)

    def raw_absolute_frame(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """TrackingCommand absolute motion frame (start + time_steps)."""
        if env_ids is None:
            return self.motion_start_time_steps.to(
                dtype=torch.long
            ) + self.time_steps.to(dtype=torch.long)
        return self.motion_start_time_steps[env_ids].to(
            dtype=torch.long
        ) + self.time_steps[env_ids].to(dtype=torch.long)

    def reference_contact_mask(self) -> torch.Tensor:
        """Raw motion-sidecar contact labels for the current absolute frame.

        This intentionally does not allocate TCRS buffers or run Phase-A.  It
        is the original motion's two-foot contact timing after the same
        full-clip/RSI frame selection used by the frozen SONIC command.
        """
        cache = getattr(self, "reference_contact_events", None)
        if cache is None or not hasattr(cache, "contact_mask"):
            raise RuntimeError(
                "reference contact sidecar is unavailable; set "
                "reference_contact_events_manifest='auto' for this task"
            )
        motion_ids = self.motion_ids.to(device=self.device, dtype=torch.long)
        frames = self.raw_absolute_frame().to(device=self.device, dtype=torch.long)
        lengths = cache.frame_offsets[motion_ids + 1] - cache.frame_offsets[motion_ids]
        frames = torch.minimum(frames.clamp_min(0), lengths - 1)
        index = cache.frame_offsets[motion_ids] + frames
        return cache.contact_mask[index].float()

    def reference_contact_confidence(self) -> torch.Tensor:
        """Per-foot confidence paired with :meth:`reference_contact_mask`."""
        cache = getattr(self, "reference_contact_events", None)
        if cache is None or not hasattr(cache, "contact_confidence"):
            raise RuntimeError(
                "reference contact sidecar confidence is unavailable; set "
                "reference_contact_events_manifest='auto' for this task"
            )
        motion_ids = self.motion_ids.to(device=self.device, dtype=torch.long)
        frames = self.raw_absolute_frame().to(device=self.device, dtype=torch.long)
        lengths = cache.frame_offsets[motion_ids + 1] - cache.frame_offsets[motion_ids]
        frames = torch.minimum(frames.clamp_min(0), lengths - 1)
        index = cache.frame_offsets[motion_ids] + frames
        return cache.contact_confidence[index].clamp(0.0, 1.0)


@configclass
class TerrainAdaptiveTrackingCommandCfg(TrackingCommandCfg):
    """Motion tracking with terrain-aligned resets and sidecar contact labels."""

    class_type: type = TerrainAdaptiveTrackingCommand
    debug_vis_body: bool = False
    max_num_load_motions: int | None = None
    terminate_on_motion_complete: bool = True
    sample_start_with_episode_horizon: bool = True
    start_from_first_frame: bool = True
    rebase_rsi_xy_to_env_origin: bool = True
    reference_contact_events_manifest: str | None = None


def motion_completed(
    env: ManagerBasedRLEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Terminate envs whose assigned motion clip has reached its last frame."""
    command = env.command_manager.get_term(command_name)
    done = getattr(command, "motion_completed", None)
    if torch.is_tensor(done):
        return done
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
