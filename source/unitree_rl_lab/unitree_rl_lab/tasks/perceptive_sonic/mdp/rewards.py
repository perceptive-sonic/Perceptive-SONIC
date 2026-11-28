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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/rewards.py
# Description:
#     Rewards for the released Teacher and Student tasks.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Rewards for the released Teacher and Student tasks."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply, quat_error_magnitude


def remove_zero_force_sigmoid_tail(
    confidence: torch.Tensor,
    *,
    force_threshold: float,
    force_soft_scale: float,
) -> torch.Tensor:
    """Map soft-contact confidence at zero force exactly to zero.

    ``sigmoid((|F|-threshold)/scale)`` otherwise has a positive tail in flight;
    normalizing a stance score by that tail would create an airborne reward.
    """
    scale = max(float(force_soft_scale), 1.0e-4)
    floor = torch.sigmoid(
        torch.as_tensor(
            -float(force_threshold) / scale,
            device=confidence.device,
            dtype=confidence.dtype,
        )
    )
    return ((confidence - floor) / (1.0 - floor)).clamp(0.0, 1.0)


SOLE_OFFSET_LOCAL = (0.035, 0.0, -0.035)


# Keybody Rewards

_FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def track_error_relative_body_pos(
    env: ManagerBasedRLEnv, command_name: str, body_names: list[str] | None = None
) -> torch.Tensor:
    from gear_sonic.envs.manager_env.mdp.commands import _get_body_indexes

    from .utils.motion_geometry import body_pos_relative_robot_anchored

    command = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    reference = body_pos_relative_robot_anchored(command)
    error = torch.linalg.norm(
        reference[:, tracked] - command.robot_body_pos_w[:, tracked], dim=-1
    )
    return error.mean(dim=-1)


def track_error_relative_body_ori(
    env: ManagerBasedRLEnv, command_name: str, body_names: list[str] | None = None
) -> torch.Tensor:
    from gear_sonic.envs.manager_env.mdp.commands import _get_body_indexes

    command = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    error = quat_error_magnitude(
        command.body_quat_relative_w[:, tracked], command.robot_body_quat_w[:, tracked]
    )
    return error.mean(dim=-1)


def _gauss_from_unit_sq(
    err_over_sigma_sq: torch.Tensor, maha_coef: float = 0.5
) -> torch.Tensor:
    """Gaussian kernel on already-normalized squared error.

    ``maha_coef`` controls the exponent of the normalized squared error.
    """
    coef = max(float(maha_coef), 0.0)
    return torch.exp(-coef * err_over_sigma_sq)


def track_sonic_anchor_pos_xy_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std_xy: float = 0.3,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Dense anchor XY cost vs *raw* motion reference (not Phase-A TCRS root).

    Keeps global pelvis trajectory tied to frozen SONIC / motion-lib anchor while
    terrain KB supervises feet only. Pair with a negative env weight.
    """
    cmd = _motion_cmd(env, command_name)
    err = torch.linalg.norm(
        cmd.anchor_pos_w[:, :2] - cmd.robot_anchor_pos_w[:, :2], dim=-1
    )
    sigma = max(float(std_xy), 1e-06)
    return 1.0 - _gauss_from_unit_sq((err / sigma).square(), maha_coef)


def track_sonic_anchor_rel_z_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    asset_cfg: SceneEntityCfg | None = None,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
    std_z: float = 0.45,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Pelvis height above mean sole Z vs raw motion; looser than global XYZ.

    ``rel_z = anchor_z - mean(ref_sole_z)`` compared to the robot analogue.
    This avoids fighting planted feet when Phase-A root quality is weak.
    """
    cmd = _motion_cmd(env, command_name)
    ref_sole = ref_sole_pos_w(
        env,
        command_name,
        foot_body_names=_FOOT_BODY_NAMES,
        sole_offset_local=sole_offset_local,
    )
    ref_rel_z = cmd.anchor_pos_w[:, 2] - ref_sole[..., 2].mean(dim=-1)
    robot_sole = robot_sole_pos_w(
        env,
        ensure_two_foot_entity(env, asset_cfg, name="robot"),
        sole_offset_local=sole_offset_local,
    )
    robot_rel_z = cmd.robot_anchor_pos_w[:, 2] - robot_sole[..., 2].mean(dim=-1)
    err = (robot_rel_z - ref_rel_z).abs()
    sigma = max(float(std_z), 1e-06)
    return 1.0 - _gauss_from_unit_sq((err / sigma).square(), maha_coef)


def _lin_vel_xy_sigma(
    ref_speed: torch.Tensor,
    *,
    std_v: float | None,
    std_v_lo: float,
    std_v_hi: float,
    ref_speed_lo: float,
    ref_speed_hi: float,
) -> torch.Tensor:
    """Planar velocity scale from a fixed value or reference speed."""
    if std_v is not None:
        return torch.full(
            (ref_speed.shape[0],),
            max(float(std_v), 1e-06),
            device=ref_speed.device,
            dtype=ref_speed.dtype,
        )
    lo_s = float(ref_speed_lo)
    hi_s = float(ref_speed_hi)
    if hi_s <= lo_s:
        raise ValueError(f"ref_speed_lo/hi must satisfy lo < hi, got {lo_s}, {hi_s}")
    u = ((ref_speed - lo_s) / (hi_s - lo_s)).clamp(0.0, 1.0)
    sigma = float(std_v_lo) + (float(std_v_hi) - float(std_v_lo)) * u
    return sigma.clamp(min=1e-06)


def track_sonic_anchor_lin_vel_xy(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std_v: float | None = None,
    std_v_lo: float = 0.2,
    std_v_hi: float = 0.5,
    ref_speed_lo: float = 0.25,
    ref_speed_hi: float = 0.45,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian on raw-motion **anchor body** planar velocity (world).

    Body identity: ``cfg.anchor_body`` (Perceptive SONIC = ``"pelvis"``), which
    is G1's floating-base / root link — **not** ``torso_link``. Both sides use
    the same name via ``motion_anchor_body_index`` / ``robot_anchor_body_index``.

    Sources (world frame, current motion time)::

        v_raw   = motion_lib.get_body_lin_vel_w(...)[:, pelvis]
        v_robot = robot.data.body_lin_vel_w[:, pelvis]
        r = exp(-maha_coef * ||v_robot_xy - v_raw_xy||^2 / σ_v^2)

    Uses **raw motion-lib** velocities (``TrackingCommand.anchor_lin_vel_w``).
    TerrainAdaptive only rebases ``anchor_pos_w`` XY; it does **not** replace
    these with Phase-A ``tcrs_root_lin_vel``. Omit ``vz`` so stair elevation
    changes are not forced back to flat-clip vertical speed.

    ``σ_v`` is gated by reference planar speed ``‖(v_x, v_y)‖``:
    ``≤ ref_speed_lo → std_v_lo``, ``≥ ref_speed_hi → std_v_hi``, linear mid.
    An explicit ``std_v`` overrides the speed-dependent scale.
    """
    cmd = _motion_cmd(env, command_name)
    v_ref = cmd.anchor_lin_vel_w[:, :2]
    err = cmd.robot_anchor_lin_vel_w[:, :2] - v_ref
    sigma = _lin_vel_xy_sigma(
        v_ref.norm(dim=-1),
        std_v=std_v,
        std_v_lo=std_v_lo,
        std_v_hi=std_v_hi,
        ref_speed_lo=ref_speed_lo,
        ref_speed_hi=ref_speed_hi,
    )
    return _gauss_from_unit_sq(
        (err / sigma.unsqueeze(-1)).square().sum(dim=-1), maha_coef
    )


def track_anchor_ori_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.25,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Dense anchor-orientation cost without a dead zone.

    ``e = quat_error_magnitude(q_ref, q_robot)`` (rad), then::

        C = 1 - exp(-maha_coef (e / σ)^2) ∈ [0, 1)

    Default ``maha_coef=0.5``. SONIC-table alignment uses ``maha_coef=1.0``.
    Small errors → small cost; large errors saturate toward 1. Pair with a
    negative env weight (V3.1 style bucket uses ``weight=-0.25`` on
    ``track_sonic_anchor_ori``).
    """
    cmd = _motion_cmd(env, command_name)
    err = quat_error_magnitude(cmd.anchor_quat_w, cmd.robot_anchor_quat_w)
    return 1.0 - _gauss_from_unit_sq((err / max(float(std), 1e-06)).square(), maha_coef)


def track_relative_body_pos_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.1,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Dense mean relative body-position cost: ``1 - exp(-maha_coef (e/σ)^2)``."""
    err = track_error_relative_body_pos(env, command_name, body_names)
    return 1.0 - _gauss_from_unit_sq((err / max(float(std), 1e-06)).square(), maha_coef)


def track_relative_body_ori_neg_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.25,
    maha_coef: float = 0.5,
) -> torch.Tensor:
    """Dense mean relative body-ori cost: ``1 - exp(-maha_coef (e/σ)^2)``."""
    err = track_error_relative_body_ori(env, command_name, body_names)
    return 1.0 - _gauss_from_unit_sq((err / max(float(std), 1e-06)).square(), maha_coef)


def track_sonic_anchor_pos_xy_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std_xy: float = 0.3,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_sonic_anchor_pos_xy_neg_gaussian``."""
    return 1.0 - track_sonic_anchor_pos_xy_neg_gaussian(
        env, command_name=command_name, std_xy=std_xy, maha_coef=maha_coef
    )


def track_sonic_anchor_rel_z_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    asset_cfg: SceneEntityCfg | None = None,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
    std_z: float = 0.5,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_sonic_anchor_rel_z_neg_gaussian``."""
    return 1.0 - track_sonic_anchor_rel_z_neg_gaussian(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        sole_offset_local=sole_offset_local,
        std_z=std_z,
        maha_coef=maha_coef,
    )


def track_sonic_anchor_ori_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    std: float = 0.4,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_anchor_ori_neg_gaussian``."""
    return 1.0 - track_anchor_ori_neg_gaussian(
        env, command_name=command_name, std=std, maha_coef=maha_coef
    )


def track_relative_body_pos_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.3,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_relative_body_pos_neg_gaussian``."""
    return 1.0 - track_relative_body_pos_neg_gaussian(
        env,
        command_name=command_name,
        body_names=body_names,
        std=std,
        maha_coef=maha_coef,
    )


def track_relative_body_ori_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.4,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian twin of ``track_relative_body_ori_neg_gaussian``."""
    return 1.0 - track_relative_body_ori_neg_gaussian(
        env,
        command_name=command_name,
        body_names=body_names,
        std=std,
        maha_coef=maha_coef,
    )


def track_relative_body_lin_vel_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 1.0,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian on mean body linear-velocity MSE (gear_sonic style).

    ``r = exp(-maha_coef · mean_j ‖v_j − v̂_j‖² / σ²)`` over selected bodies.
    """
    from gear_sonic.envs.manager_env.mdp.commands import _get_body_indexes

    cmd = _motion_cmd(env, command_name)
    tracked = _get_body_indexes(cmd, body_names)
    vel_diff = cmd.body_lin_vel_w[:, tracked] - cmd.robot_body_lin_vel_w[:, tracked]
    mean_sq = (vel_diff * vel_diff).sum(dim=-1).mean(dim=-1)
    sigma = max(float(std), 1e-06)
    return _gauss_from_unit_sq(mean_sq / (sigma * sigma), maha_coef)


def track_relative_body_ang_vel_gaussian(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 3.14,
    maha_coef: float = 1.0,
) -> torch.Tensor:
    """Positive Gaussian on mean body angular-velocity MSE (gear_sonic style)."""
    from gear_sonic.envs.manager_env.mdp.commands import _get_body_indexes

    cmd = _motion_cmd(env, command_name)
    tracked = _get_body_indexes(cmd, body_names)
    vel_diff = cmd.body_ang_vel_w[:, tracked] - cmd.robot_body_ang_vel_w[:, tracked]
    mean_sq = (vel_diff * vel_diff).sum(dim=-1).mean(dim=-1)
    sigma = max(float(std), 1e-06)
    return _gauss_from_unit_sq(mean_sq / (sigma * sigma), maha_coef)


def _motion_cmd(env: ManagerBasedRLEnv, command_name: str = "motion"):
    return env.command_manager.get_term(command_name)


def ensure_two_foot_entity(
    env: ManagerBasedRLEnv,
    entity_cfg: SceneEntityCfg | None,
    *,
    name: str,
    body_names: tuple[str, ...] | list[str] = _FOOT_BODY_NAMES,
) -> SceneEntityCfg:
    """Resolve ``SceneEntityCfg`` to exactly two feet in L/R order.

    Isaac Lab defaults ``body_ids=slice(None)`` (all bodies). Checking
    ``body_ids is None`` therefore skips ``resolve`` and silently indexes ~30
    links — the KeyBody long-train crash mode.
    """
    if entity_cfg is None:
        entity_cfg = SceneEntityCfg(
            name, body_names=list(body_names), preserve_order=True
        )
    if entity_cfg.body_names is None:
        entity_cfg.body_names = list(body_names)
    entity_cfg.preserve_order = True
    body_ids = entity_cfg.body_ids
    needs_resolve = (
        isinstance(body_ids, slice)
        or isinstance(body_ids, int)
        or (not hasattr(body_ids, "__len__"))
        or (len(body_ids) != 2)
    )
    if needs_resolve:
        entity_cfg.resolve(env.scene)
    body_ids = entity_cfg.body_ids
    if isinstance(body_ids, (slice, int)) or len(body_ids) != 2:
        raise ValueError(
            f"{name} foot entity must resolve to 2 bodies (L/R); got body_ids={body_ids!r}, body_names={entity_cfg.body_names!r}"
        )
    return entity_cfg


def robot_sole_pos_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg | None = None,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
) -> torch.Tensor:
    """World sole centers ``(N, 2, 3)`` = ankle pose ⊕ rotated ``SOLE_OFFSET_LOCAL``."""
    asset_cfg = ensure_two_foot_entity(env, asset_cfg, name="robot")
    asset: Articulation = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    foot_pos = asset.data.body_pos_w[:, body_ids, :]
    foot_quat = asset.data.body_quat_w[:, body_ids, :]
    if foot_pos.shape[-2] != 2:
        raise RuntimeError(
            f"robot_sole_pos_w expected (N, 2, 3); got foot_pos.shape={tuple(foot_pos.shape)}"
        )
    off = torch.tensor(sole_offset_local, device=env.device, dtype=foot_pos.dtype).view(
        1, 1, 3
    )
    off = off.expand(foot_pos.shape[0], foot_pos.shape[1], 3)
    return foot_pos + quat_apply(foot_quat, off)


def ref_sole_pos_w(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    foot_body_names: tuple[str, ...] | list[str] = _FOOT_BODY_NAMES,
    sole_offset_local: tuple[float, float, float] = SOLE_OFFSET_LOCAL,
) -> torch.Tensor:
    """Raw motion-lib sole centers ``(N, 2, 3)`` (ankle ⊕ ``SOLE_OFFSET_LOCAL``)."""
    from gear_sonic.envs.manager_env.mdp.commands import _get_body_indexes

    cmd = _motion_cmd(env, command_name)
    foot_ids = _get_body_indexes(cmd, list(foot_body_names))
    ankle_pos = cmd.body_pos_w[:, foot_ids, :]
    ankle_quat = cmd.body_quat_w[:, foot_ids, :]
    if ankle_pos.shape[-2] != 2:
        raise RuntimeError(
            f"ref_sole_pos_w expected (N, 2, 3); got ankle_pos.shape={tuple(ankle_pos.shape)}"
        )
    off = torch.tensor(
        sole_offset_local, device=env.device, dtype=ankle_pos.dtype
    ).view(1, 1, 3)
    off = off.expand(ankle_pos.shape[0], ankle_pos.shape[1], 3)
    return ankle_pos + quat_apply(ankle_quat, off)


# Balanced Terrain Rewards


def terrain_tracking_deadzone(
    env: ManagerBasedRLEnv,
    dead_lo: float = 0.0,
    dead_hi: float = 0.05,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Smooth error dead-zone that grows with curriculum terrain level.

    ``δ = dead_lo + (dead_hi - dead_lo) · u``, ``u ∈ [0, 1]`` from terrain level.
    Used only for lower-limb / foot reference tracking so hard rows tolerate
    plant corrections without globally weakening upper-body style.
    """
    lo = float(dead_lo)
    hi = float(dead_hi)
    if lo < 0.0 or hi < lo:
        raise ValueError(f"dead_lo/hi must satisfy 0 <= lo <= hi, got {lo}, {hi}")
    u = terrain_curriculum_level_gate(env, terrain_name=terrain_name)
    return lo + (hi - lo) * u


def _pos_gauss_with_deadzone(
    err: torch.Tensor,
    *,
    std: float | torch.Tensor,
    maha_coef: float,
    deadzone: float | torch.Tensor,
) -> torch.Tensor:
    """``exp(-maha · (ReLU(e − δ)/σ)²)`` — free band inside ``δ`` (positive)."""
    if torch.is_tensor(deadzone):
        eff = torch.relu(err - deadzone.to(device=err.device, dtype=err.dtype))
    else:
        eff = torch.relu(err - float(deadzone))
    if torch.is_tensor(std):
        sigma = std.to(device=err.device, dtype=err.dtype).clamp(min=1e-06)
    else:
        sigma = max(float(std), 1e-06)
    coef = max(float(maha_coef), 0.0)
    return torch.exp(-coef * (eff / sigma).square())


def track_relative_body_pos_gaussian_lower_level_deadzone(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.45,
    maha_coef: float = 1.0,
    dead_lo: float = 0.02,
    dead_hi: float = 0.1,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Track lower-body position with a curriculum-dependent dead zone."""
    err = track_error_relative_body_pos(env, command_name, body_names)
    dz = terrain_tracking_deadzone(env, dead_lo, dead_hi, terrain_name)
    return _finite_reward(
        _pos_gauss_with_deadzone(err, std=std, maha_coef=maha_coef, deadzone=dz)
    )


def track_relative_body_ori_gaussian_lower_level_deadzone(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    body_names: list[str] | None = None,
    std: float = 0.5,
    maha_coef: float = 1.0,
    dead_lo: float = 0.1,
    dead_hi: float = 0.3,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Track lower-body orientation with a curriculum-dependent dead zone."""
    err = track_error_relative_body_ori(env, command_name, body_names)
    dz = terrain_tracking_deadzone(env, dead_lo, dead_hi, terrain_name)
    return _finite_reward(
        _pos_gauss_with_deadzone(err, std=std, maha_coef=maha_coef, deadzone=dz)
    )


# Perceptive Rewards


def _as_ray_caster(env: ManagerBasedRLEnv, cfg: SceneEntityCfg) -> RayCaster:
    return env.scene.sensors[cfg.name]


def _finite_reward(x: torch.Tensor) -> torch.Tensor:
    """Belt-and-suspenders: never return NaN/Inf rewards into the PPO buffer."""
    return sanitize_nonfinite(x, nan=0.0, posinf=0.0, neginf=0.0)


def _publish_r3a_reward_diagnostics(
    env: ManagerBasedRLEnv, metrics: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> None:
    """Expose masked per-foot diagnostics for the Teacher TensorBoard logger.

    Values stay on device and only the latest simulator step is retained.  The
    runner reduces them globally and by terrain column; this avoids a GPU→CPU
    synchronization in every reward call.
    """
    store = getattr(env, "_r3a_reward_diagnostics", None)
    if store is None:
        store = {}
        env._r3a_reward_diagnostics = store
    for name, (value, mask) in metrics.items():
        store[name] = (value.detach(), mask.detach())


def _terrain_type_names_by_column(env: ManagerBasedRLEnv) -> list[str]:
    """Return terrain-generator sub-terrain name for each terrain column."""
    terrain = getattr(env.scene, "terrain", None)
    origins = getattr(terrain, "terrain_origins", None)
    if terrain is None or origins is None:
        return []
    num_cols = int(origins.shape[1])
    cache_key = "_perceptive_sonic_terrain_type_names_by_column"
    cached = getattr(env, cache_key, None)
    if isinstance(cached, list) and len(cached) == num_cols:
        return cached
    cfg = getattr(terrain, "cfg", None)
    gen = getattr(cfg, "terrain_generator", None) if cfg is not None else None
    mixed_names = getattr(gen, "column_type_names", None)
    if callable(mixed_names):
        names = list(mixed_names())
        if len(names) == num_cols:
            setattr(env, cache_key, names)
            return names
    sub_terrains = getattr(gen, "sub_terrains", None)
    if not sub_terrains:
        names = ["unknown"] * num_cols
        setattr(env, cache_key, names)
        return names
    terrain_names = list(sub_terrains.keys())
    proportions = [
        float(getattr(sub_terrains[name], "proportion", 0.0)) for name in terrain_names
    ]
    total = sum((max(p, 0.0) for p in proportions))
    if total <= 0.0:
        names = ["unknown"] * num_cols
        setattr(env, cache_key, names)
        return names
    cdf, running = ([], 0.0)
    for p in proportions:
        running += max(p, 0.0) / total
        cdf.append(running)
    out: list[str] = []
    for col in range(num_cols):
        q = col / max(num_cols, 1) + 0.001
        idx = 0
        while idx < len(cdf) - 1 and q >= cdf[idx]:
            idx += 1
        out.append(terrain_names[idx])
    setattr(env, cache_key, out)
    return out


def _env_on_terrain_types(
    env: ManagerBasedRLEnv, type_names: Sequence[str]
) -> torch.Tensor:
    """Bool mask ``(N,)``: True when this env's PECP column name is in ``type_names``."""
    device = env.device
    n = int(env.num_envs)
    if not type_names:
        return torch.zeros(n, device=device, dtype=torch.bool)
    terrain = getattr(env.scene, "terrain", None)
    terrain_types = (
        getattr(terrain, "terrain_types", None) if terrain is not None else None
    )
    if terrain_types is None:
        return torch.zeros(n, device=device, dtype=torch.bool)
    col_names = _terrain_type_names_by_column(env)
    if not col_names:
        return torch.zeros(n, device=device, dtype=torch.bool)
    name_set = {str(name) for name in type_names}
    cols = [idx for idx, name in enumerate(col_names) if str(name) in name_set]
    if not cols:
        return torch.zeros(n, device=device, dtype=torch.bool)
    cols_t = torch.as_tensor(cols, device=device, dtype=terrain_types.dtype)
    return (terrain_types[:, None] == cols_t[None, :]).any(dim=1)


def _validate_paired_body_semantics(
    asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, *, caller: str
) -> None:
    """Reject a silent left/right permutation between asset and contact lanes."""
    asset_names = list(asset_cfg.body_names or [])
    sensor_names = list(sensor_cfg.body_names or [])
    if asset_names != sensor_names:
        raise ValueError(
            f"{caller}: asset/contact foot order differs: asset={asset_names}, contact={sensor_names}. Set preserve_order=True."
        )


def _foot_terrain_heights(scanner: RayCaster) -> torch.Tensor:
    """Terrain hit heights ``(N, N_f)``; non-finite hits → deep hole."""
    hits = scanner.data.ray_hits_w[..., 2]
    return torch.where(torch.isfinite(hits), hits, torch.full_like(hits, -1000.0))


def _foot_gaps(
    asset: Articulation, body_id: int, scanner: RayCaster, sole_z_offset: float
) -> torch.Tensor:
    """Per-sample sole–terrain gap ``g = z_sole - h`` with shape ``(N, N_f)``."""
    sole_z = asset.data.body_pos_w[:, body_id, 2] + sole_z_offset
    terrain_z = _foot_terrain_heights(scanner)
    return sole_z.unsqueeze(-1) - terrain_z


def _stance_contact(
    contact_sensor: ContactSensor,
    body_ids: Sequence[int] | torch.Tensor,
    force_threshold: float,
) -> torch.Tensor:
    """Binary contact ``c_f`` with shape ``(N, B_f)``."""
    forces = contact_sensor.data.net_forces_w[:, body_ids, :]
    return torch.linalg.norm(forces, dim=-1) > force_threshold


def _stance_contact_confidence(
    contact_sensor: ContactSensor,
    body_ids: Sequence[int] | torch.Tensor,
    force_threshold: float,
    *,
    soft: bool = False,
    force_soft_scale: float | None = None,
) -> torch.Tensor:
    """Contact confidence in ``[0, 1]`` with shape ``(N, B_f)``.

    Hard mode matches :func:`_stance_contact`. Soft mode uses a sigmoid on
    force magnitude so swing↔stance does not square-wave at the threshold.
    """
    force_mag = torch.linalg.norm(
        contact_sensor.data.net_forces_w[:, body_ids, :], dim=-1
    )
    if not soft:
        return (force_mag > float(force_threshold)).to(force_mag.dtype)
    scale = (
        float(force_soft_scale)
        if force_soft_scale is not None
        else max(0.35 * float(force_threshold), 1.0)
    )
    return torch.sigmoid((force_mag - float(force_threshold)) / scale)


_DEFAULT_SWEPT_CLEARANCE_DISABLE_TERRAIN: tuple[str, ...] = (
    "flat",
    "rough",
    "rough_pyramid_slope",
    "long_slope_course",
)


def _yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Extract yaw from Isaac Lab's scalar-first quaternion convention."""
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate arbitrary leading batches of XY vectors by broadcastable yaw."""
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    x, y = xy.unbind(dim=-1)
    return torch.stack((cos_yaw * x - sin_yaw * y, sin_yaw * x + cos_yaw * y), dim=-1)


def _support_fraction(
    asset: Articulation,
    body_ids: Sequence[int] | torch.Tensor,
    scanners: Sequence[RayCaster],
    support_eps: float,
    sole_z_offset: float,
) -> torch.Tensor:
    """Per-foot sole support fraction with shape ``(N, 2)``."""
    supports = []
    for i, scanner in enumerate(scanners):
        gaps = _foot_gaps(asset, int(body_ids[i]), scanner, sole_z_offset)
        supports.append((gaps.abs() < support_eps).float().mean(dim=-1))
    return torch.stack(supports, dim=-1)


def _actual_stance_support_terms(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    support_eps: float,
    force_threshold: float,
    sole_z_offset: float,
    max_support_height_error: float,
    force_soft_scale: float,
    support_soft_scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return smooth actual ``(reward, contact_gate, per_foot_support)``.

    The support geometry is the real scanner footprint under each foot.  A
    zero-force correction removes the non-zero sigmoid tail in flight, so the
    normalized score cannot be farmed while both feet are airborne.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    scanners = (
        _as_ray_caster(env, left_height_scanner_cfg),
        _as_ray_caster(env, right_height_scanner_cfg),
    )
    if len(asset_cfg.body_ids) != 2 or len(sensor_cfg.body_ids) != 2:
        raise ValueError("actual stance support expects exactly two foot bodies")
    _validate_paired_body_semantics(
        asset_cfg, sensor_cfg, caller="actual stance support"
    )
    support = torch.stack(
        tuple(
            (
                footprint_support_fraction(
                    scanner.data.ray_hits_w[..., 2],
                    support_eps=support_eps,
                    expected_sole_z=asset.data.body_pos_w[
                        :, int(asset_cfg.body_ids[foot_index]), 2
                    ]
                    + float(sole_z_offset),
                    max_height_error=max_support_height_error,
                    soft=True,
                    soft_scale=support_soft_scale,
                )
                for foot_index, scanner in enumerate(scanners)
            )
        ),
        dim=-1,
    )
    raw_contact = _stance_contact_confidence(
        contact_sensor,
        sensor_cfg.body_ids,
        force_threshold,
        soft=True,
        force_soft_scale=force_soft_scale,
    )
    contact = remove_zero_force_sigmoid_tail(
        raw_contact, force_threshold=force_threshold, force_soft_scale=force_soft_scale
    )
    contact_mass = contact.sum(dim=-1)
    contact_gate = contact_mass.clamp(0.0, 1.0)
    quality = (contact * support).sum(dim=-1) / contact_mass.clamp(min=1e-06)
    reward = _finite_reward(contact_gate * quality)
    return (reward, contact_gate, support)


def foot_unsupported_touchdown_binary_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    support_eps: float = 0.02,
    force_threshold: float = 50.0,
    min_air_time: float = 0.08,
    sole_z_offset: float = -0.035,
    min_support: float = 1.0,
    disable_terrain_type_names: Sequence[str] | None = None,
) -> torch.Tensor:
    """Rising-edge touchdown: 1 if sole support < ``min_support`` (per foot).

    Hard footprint fraction + first contact sample after ``min_air_time`` flight.
    Sums over feet that touch down on this step.

    ``disable_terrain_type_names`` zeros the penalty on matching PECP columns
    (e.g. ``rough`` / ``rough_pyramid_slope``), where partial sole contact is
    expected from noise / incline rather than edge/hole touchdowns.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_ids = asset_cfg.body_ids
    contact_ids = sensor_cfg.body_ids
    scanners = (
        _as_ray_caster(env, left_height_scanner_cfg),
        _as_ray_caster(env, right_height_scanner_cfg),
    )
    support = _support_fraction(asset, body_ids, scanners, support_eps, sole_z_offset)
    contact = _stance_contact(contact_sensor, contact_ids, force_threshold)
    contact_time = contact_sensor.data.current_contact_time[:, contact_ids]
    last_air_time = contact_sensor.data.last_air_time[:, contact_ids]
    step_dt = float(getattr(env, "step_dt", 0.02) or 0.02)
    gate = (
        contact
        & (contact_time > 0.0)
        & (contact_time <= step_dt * 1.01)
        & (last_air_time >= float(min_air_time))
    )
    loss = unsupported_touchdown_binary_loss(support, gate, min_support=min_support)
    if disable_terrain_type_names:
        disabled = _env_on_terrain_types(env, disable_terrain_type_names)
        loss = loss * (~disabled).to(dtype=loss.dtype)
    return _finite_reward(loss)


def _actual_swing_fz_gate(
    contact_sensor: ContactSensor,
    body_ids: Sequence[int] | torch.Tensor,
    force_threshold: float,
) -> torch.Tensor:
    """Per-foot actual swing gate: ``|F_z| < force_threshold`` (shape ``(N, B_f)``)."""
    fz = contact_sensor.data.net_forces_w[:, body_ids, 2].abs()
    return (fz < float(force_threshold)).to(dtype=fz.dtype)


def _cached_height_query_for_env(env: ManagerBasedRLEnv):
    """Lazy ``IsaacMeshHeightQuery`` cached on the env for reward-time sampling."""
    from .utils.terrain_height_query import make_height_query_for_env

    base = env.unwrapped if hasattr(env, "unwrapped") else env
    hq = getattr(base, "_pecp_reward_height_query", None)
    if hq is None:
        hq = make_height_query_for_env(base)
        setattr(base, "_pecp_reward_height_query", hq)
    return hq


def foot_swept_clearance_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    command_name: str = "motion",
    force_threshold: float = 15.0,
    sole_z_offset: float = -0.035,
    lookahead_frames: int = 2,
    target_clearance: float = 0.0,
    clearance_std: float = 0.06,
    disable_terrain_type_names: Sequence[str]
    | None = _DEFAULT_SWEPT_CLEARANCE_DISABLE_TERRAIN,
    height_scanner_cfg: SceneEntityCfg | None = None,
    frame_dt: float = 0.1,
    corridor_radius: float = 0.1,
    clearance_margin: float = 0.05,
    lift_speed: float = 0.35,
    sigma_c: float = 0.05,
    max_underclearance: float | None = 0.2,
    max_penalty: float | None = 2.0,
    smooth_signals: bool = False,
    aggregate: str | None = None,
    soft_beta: float = 30.0,
    membership_scale: float | None = None,
    huber_delta: float | None = None,
    soft_cap: bool = False,
    force_soft_scale: float | None = None,
    over_clearance_slack: float | None = None,
    over_weight: float = 0.35,
    max_overclearance: float | None = 0.25,
) -> torch.Tensor:
    """Positive gaussian clearance vs future-ref max terrain (simplified swept).

    Replaces the old corridor / ``lift_speed`` envelope penalty.  For each foot
    that is in **actual** swing (``|F_z| < force_threshold``):

    1. Take ``lookahead_frames`` reference foot XY poses, including the current
       reference frame.  With the default 0.1-s spacing and
       ``lookahead_frames=2``, this is ``[t, t+0.1]`` s.
    2. Re-anchor that future path from the motion anchor onto the **current
       robot anchor** (XY translate + yaw align).
    3. ``HeightQuery.sample_heights`` at those XY → per-foot max terrain Z.
    4. ``clearance = sole_z_actual - max_terrain_z``; score with
       ``exp(-(ReLU(h_target - clearance)/std)^2)`` (default ``h_target=0.0``).

    Stance feet (``|F_z| ≥ threshold``) contribute 0.  By default the term is
    also zeroed on flat / slope / rough PECP columns
    (``flat``, ``rough``, ``rough_pyramid_slope``, ``long_slope_course``).
    Env weight should be **positive**.

    Extra keyword arguments are accepted for configuration compatibility.
    """
    del (
        height_scanner_cfg,
        frame_dt,
        corridor_radius,
        clearance_margin,
        lift_speed,
        sigma_c,
        max_underclearance,
        max_penalty,
        smooth_signals,
        aggregate,
        soft_beta,
        membership_scale,
        huber_delta,
        soft_cap,
        force_soft_scale,
        over_clearance_slack,
        over_weight,
        max_overclearance,
    )
    if lookahead_frames <= 0:
        raise ValueError("lookahead_frames must be positive")
    if clearance_std <= 0.0:
        raise ValueError("clearance_std must be positive")
    if target_clearance < 0.0:
        raise ValueError("target_clearance must be non-negative")
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    command = env.command_manager.get_term(command_name)
    body_ids = asset_cfg.body_ids
    contact_ids = sensor_cfg.body_ids
    if len(body_ids) != 2 or len(contact_ids) != 2:
        raise ValueError(
            "foot_swept_clearance_penalty expects exactly two foot bodies."
        )
    command_body_names = list(command.cfg.body_names)
    try:
        command_foot_ids = [
            command_body_names.index(name) for name in asset_cfg.body_names
        ]
    except ValueError as exc:
        raise ValueError(
            f"Reward feet {list(asset_cfg.body_names)} are not all present in motion body_names."
        ) from exc
    num_frames = min(int(lookahead_frames), int(command.num_future_frames))
    if num_frames <= 0:
        return torch.zeros(
            env.num_envs, device=asset.device, dtype=asset.data.body_pos_w.dtype
        )
    future_body_pos = command.body_pos_w_multi_future.view(
        env.num_envs, command.num_future_frames, command.num_bodies, 3
    )[:, :num_frames]
    ref_anchor_xy = command.anchor_pos_w[:, None, None, :2]
    relative_xy = future_body_pos[..., :2] - ref_anchor_xy
    yaw_delta = _yaw_from_quat_wxyz(command.robot_anchor_quat_w) - _yaw_from_quat_wxyz(
        command.anchor_quat_w
    )
    aligned_xy = _rotate_xy(relative_xy, yaw_delta[:, None, None])
    aligned_xy = aligned_xy + command.robot_anchor_pos_w[:, None, None, :2]
    swing = _actual_swing_fz_gate(contact_sensor, contact_ids, force_threshold)
    if disable_terrain_type_names:
        disabled = _env_on_terrain_types(env, disable_terrain_type_names)
        swing = swing * (~disabled).to(dtype=swing.dtype).unsqueeze(-1)
    hq = _cached_height_query_for_env(env)
    scores: list[torch.Tensor] = []
    clearances: list[torch.Tensor] = []
    terrain_maxes: list[torch.Tensor] = []
    for asset_body_id, command_body_id in zip(body_ids, command_foot_ids, strict=True):
        path_xy = aligned_xy[:, :, int(command_body_id), :]
        flat_xy = path_xy.reshape(env.num_envs * num_frames, 2)
        terrain_flat = hq.sample_heights(flat_xy)
        terrain = terrain_flat.reshape(env.num_envs, num_frames)
        terrain_max = terrain.amax(dim=-1)
        sole_z = asset.data.body_pos_w[:, int(asset_body_id), 2] + float(sole_z_offset)
        clearance = sole_z - terrain_max
        score = swing_clearance_gaussian_kernel(
            clearance,
            target_clearance=float(target_clearance),
            std=float(clearance_std),
        )
        scores.append(score)
        clearances.append(clearance)
        terrain_maxes.append(terrain_max)
    score_t = torch.stack(scores, dim=-1)
    reward = _finite_reward(0.5 * (swing * score_t).sum(dim=-1))
    _publish_r3a_reward_diagnostics(
        env,
        {
            "swept_clearance/height": (torch.stack(clearances, dim=-1), swing),
            "swept_clearance/kernel": (score_t, swing),
            "swept_clearance/terrain_max": (torch.stack(terrain_maxes, dim=-1), swing),
            "swept_clearance/gate": (swing, torch.ones_like(swing)),
        },
    )
    if getattr(env, "_record_r3a_reward_debug", False):
        env._r3a_swept_clearance_debug = {
            "swing_fz": swing.detach().clone(),
            "terrain_max": torch.stack(terrain_maxes, dim=1).detach().clone(),
            "clearance": torch.stack(clearances, dim=1).detach().clone(),
            "score": score_t.detach().clone(),
            "reward": reward.detach().clone(),
            "lookahead_frames": int(num_frames),
            "target_clearance": float(target_clearance),
        }
    return reward


def foot_stumble_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    ratio: float = 3.0,
    min_xy_force: float = 1.0,
    terrain_ratio_overrides: dict[str, float] | None = None,
) -> torch.Tensor:
    """Illegal foot collision: ``Σ_i 1(‖F_xy,i‖_2 > ratio |F_z,i|)``.

    Counts feet whose horizontal contact force exceeds a multiple of vertical
    force. Optional terrain overrides change that ratio only. Returns a
    positive count for use with a negative reward weight.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    penalty = feet_stumble_loss(forces, ratio=ratio, min_xy_force=min_xy_force)
    for terrain_name, terrain_ratio in (terrain_ratio_overrides or {}).items():
        if not math.isfinite(terrain_ratio) or terrain_ratio < 0:
            raise ValueError("stumble terrain ratio must be finite and non-negative")
        routed = feet_stumble_loss(
            forces, ratio=terrain_ratio, min_xy_force=min_xy_force
        )
        penalty = torch.where(
            _env_on_terrain_types(env, (terrain_name,)), routed, penalty
        )
    return penalty


def foot_slip_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    force_threshold: float = 15.0,
    sigma_s: float = 0.25,
    max_penalty: float = 1.0,
) -> torch.Tensor:
    """Stance foot slip loss ``L_slip`` (doc §15). Positive; use negative weight."""
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = _stance_contact(
        contact_sensor, sensor_cfg.body_ids, force_threshold
    ).float()
    vel_xy = sanitize_nonfinite(
        asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2],
        nan=0.0,
        posinf=1000.0,
        neginf=-1000.0,
    )
    speed_sq = torch.sum(torch.square(vel_xy), dim=-1).clamp(max=1000000.0)
    per = 0.5 * (speed_sq / max(float(sigma_s) * float(sigma_s), 1e-12))
    return gated_sum(per, contact, max_penalty=max_penalty)


def meta_action_rate_on_low_ref_lin_vel_xy_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    max_ref_lin_vel_xy: float = 0.18,
) -> torch.Tensor:
    """``||Δa_t - Δa_{t-1}||_2^2`` only when reference anchor planar speed is low.

    Hard gate on raw motion-lib ``anchor_lin_vel_w`` (pelvis / root XY), not robot
    measured velocity — so a stuck robot on stairs is not extra-penalized, while
    true stop/stand phases of the clip suppress high-frequency residual chatter.

    Default ``max_ref_lin_vel_xy=0.18`` from v6 train census (~22% frames; below
    walk cruise, covers stop-tail / start-head standing).
    """
    last_meta = getattr(env, "_last_meta_action", None)
    prev_meta = getattr(env, "_prev_meta_action", None)
    if last_meta is None or prev_meta is None:
        return torch.zeros(env.num_envs, device=env.device)
    command = env.command_manager.get_term(command_name)
    ref_vxy = torch.linalg.vector_norm(command.anchor_lin_vel_w[:, :2], dim=-1)
    gate = (ref_vxy < float(max_ref_lin_vel_xy)).to(dtype=last_meta.dtype)
    diff = sanitize_nonfinite(
        last_meta - prev_meta, nan=0.0, posinf=1000.0, neginf=-1000.0
    )
    rate = torch.sum(torch.square(diff), dim=-1)
    return _finite_reward(rate * gate)


def is_terminated(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1.0 when a non-timeout termination fired this step (HOI ``is_terminated``)."""
    tm = env.termination_manager
    return (tm.terminated & ~tm.time_outs).float()


def terrain_curriculum_level_gate(
    env: ManagerBasedRLEnv, terrain_name: str = "terrain"
) -> torch.Tensor:
    """Soft curriculum difficulty ``u ∈ [0, 1]`` from terrain *row level*.

    ``u = clamp(terrain_levels / (max_terrain_level - 1), 0, 1)``.

    Prefer this over fine height-scanner geometry for style-penalty softening:
    scanner spread saturates to 1 early on stairs/gaps, so further curriculum
    climbs stop widening ε. Level tracks the intended task hardness.
    Returns zeros when curriculum levels are unavailable (e.g. plane scenes).
    """
    n = env.num_envs
    device = env.device
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None:
        try:
            terrain = env.scene[terrain_name]
        except Exception:
            return torch.zeros(n, device=device)
    levels = getattr(terrain, "terrain_levels", None)
    if levels is None:
        return torch.zeros(n, device=device)
    max_level = getattr(terrain, "max_terrain_level", None)
    if max_level is None:
        cfg = getattr(terrain, "cfg", None)
        gen = getattr(cfg, "terrain_generator", None) if cfg is not None else None
        max_level = getattr(gen, "num_rows", None) if gen is not None else None
    max_level_f = float(max_level) if max_level is not None else 1.0
    denom = max(max_level_f - 1.0, 1.0)
    return (levels.float() / denom).clamp(0.0, 1.0)


def joint_acc_l2_level_soft(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cost_atten_alpha: float = 0.75,
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Joint acceleration L2 attenuated by curriculum level.

    ``C_eff = (Σ q̈²) · (1 - α u)``. Hard rows need larger corrective hip/knee/ankle
    acceleration for lift and clearance; without attenuation this term fights
    adaptation. Callers choose the joint mask (ankle-only vs full stance chain).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    base = torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)
    alpha = float(cost_atten_alpha)
    if alpha <= 0.0:
        return base
    u = terrain_curriculum_level_gate(env, terrain_name=terrain_name)
    scale = (1.0 - alpha * u).clamp(min=0.0)
    return base * scale


# Sidecar Contact Rewards

_SIDECAR_PREV_EXPECTED = "_sidecar_contact_prev_expected"

_SIDECAR_ACCUM_ACTUAL = "_sidecar_contact_accum_actual_s"

_SIDECAR_ACCUM_REF = "_sidecar_contact_accum_ref_s"

_SIDECAR_DEBOUNCED_ACTUAL = "_sidecar_contact_debounced_actual"

_SIDECAR_DEBOUNCE_ON_CNT = "_sidecar_contact_debounce_on_cnt"

_SIDECAR_DEBOUNCE_OFF_CNT = "_sidecar_contact_debounce_off_cnt"

_SIDECAR_ISLAND_RISE_COUNT = "_sidecar_contact_island_rise_count"

_SIDECAR_Z_FRAG = "_sidecar_contact_z_frag"

_SIDECAR_Z_DUR = "_sidecar_contact_z_dur"

_SIDECAR_STATE_NAMES = (
    _SIDECAR_PREV_EXPECTED,
    _SIDECAR_ACCUM_ACTUAL,
    _SIDECAR_ACCUM_REF,
    _SIDECAR_DEBOUNCED_ACTUAL,
    _SIDECAR_DEBOUNCE_ON_CNT,
    _SIDECAR_DEBOUNCE_OFF_CNT,
    _SIDECAR_ISLAND_RISE_COUNT,
    _SIDECAR_Z_FRAG,
    _SIDECAR_Z_DUR,
)

_SIDECAR_EP_EXPECTED_MASS = "_sidecar_ep_expected_mass"

_SIDECAR_EP_LEGAL_MASS = "_sidecar_ep_legal_mass"

_SIDECAR_EP_ACTUAL_MASS = "_sidecar_ep_actual_mass"

_SIDECAR_EP_OUT_MASS = "_sidecar_ep_out_mass"

_SIDECAR_EP_ISLANDS = "_sidecar_ep_islands"

_SIDECAR_EP_SHORTFALL_EVENTS = "_sidecar_ep_shortfall_events"

_SIDECAR_EP_EXTRA_RISING = "_sidecar_ep_extra_rising"

_SIDECAR_EP_STATE_NAMES = (
    _SIDECAR_EP_EXPECTED_MASS,
    _SIDECAR_EP_LEGAL_MASS,
    _SIDECAR_EP_ACTUAL_MASS,
    _SIDECAR_EP_OUT_MASS,
    _SIDECAR_EP_ISLANDS,
    _SIDECAR_EP_SHORTFALL_EVENTS,
    _SIDECAR_EP_EXTRA_RISING,
)

_SIDECAR_ILLEGAL_CACHE_STEP = "_sidecar_illegal_cache_step"

_SIDECAR_ILLEGAL_CACHE_OUT = "_sidecar_illegal_cache_out"

_SIDECAR_ILLEGAL_CACHE_DUR = "_sidecar_illegal_cache_dur"

_SIDECAR_ILLEGAL_CACHE_FRAG = "_sidecar_illegal_cache_frag"

_DEFAULT_FOOT_SENSOR = SceneEntityCfg(
    "contact_forces",
    body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
    preserve_order=True,
)


def _finite_sidecar_reward(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def reset_sidecar_contact_reward_state(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None = None
) -> None:
    """Clear duration / fragmentation buffers after motion / episode reset."""
    n = env.num_envs
    device = env.device
    if hasattr(env, _SIDECAR_ILLEGAL_CACHE_STEP):
        setattr(env, _SIDECAR_ILLEGAL_CACHE_STEP, None)
    if env_ids is None:
        for name in _SIDECAR_STATE_NAMES:
            setattr(env, name, torch.zeros(n, 2, device=device))
        for name in _SIDECAR_EP_STATE_NAMES:
            setattr(env, name, torch.zeros(n, device=device))
        return
    if env_ids.numel() == 0:
        return
    for name in _SIDECAR_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None:
            setattr(env, name, torch.zeros(n, 2, device=device))
            buf = getattr(env, name)
        buf[env_ids] = 0.0
    for name in _SIDECAR_EP_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None:
            setattr(env, name, torch.zeros(n, device=device))
            buf = getattr(env, name)
        buf[env_ids] = 0.0


def _ensure_sidecar_contact_state(env: ManagerBasedRLEnv) -> None:
    n = env.num_envs
    device = env.device
    for name in _SIDECAR_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None or buf.shape != (n, 2):
            setattr(env, name, torch.zeros(n, 2, device=device))
    for name in _SIDECAR_EP_STATE_NAMES:
        buf = getattr(env, name, None)
        if buf is None or buf.shape != (n,):
            setattr(env, name, torch.zeros(n, device=device))


def _clear_island_fragmentation_state(
    mask: torch.Tensor,
    debounced: torch.Tensor,
    on_cnt: torch.Tensor,
    off_cnt: torch.Tensor,
    rise_count: torch.Tensor,
) -> None:
    if not bool(mask.any()):
        return
    debounced[mask] = 0.0
    on_cnt[mask] = 0.0
    off_cnt[mask] = 0.0
    rise_count[mask] = 0.0


def _update_debounced_contact(
    want_on: torch.Tensor,
    debounced: torch.Tensor,
    on_cnt: torch.Tensor,
    off_cnt: torch.Tensor,
    *,
    debounce_on_steps: int,
    debounce_off_steps: int,
    active: torch.Tensor,
) -> torch.Tensor:
    """Hysteresis latch for soft contact → hard plant rising edges.

    Only feet with ``active`` True advance counters / latch. Returns a boolean
    ``(N, 2)`` rising-edge mask (False where inactive).
    """
    on_steps = max(int(debounce_on_steps), 1)
    off_steps = max(int(debounce_off_steps), 1)
    prev = debounced > 0.5
    on_cnt[:] = torch.where(
        active, torch.where(want_on, on_cnt + 1.0, torch.zeros_like(on_cnt)), on_cnt
    )
    off_cnt[:] = torch.where(
        active, torch.where(want_on, torch.zeros_like(off_cnt), off_cnt + 1.0), off_cnt
    )
    new_on = prev.clone()
    new_on = new_on | active & (on_cnt >= float(on_steps))
    new_on = new_on & ~(active & (off_cnt >= float(off_steps)))
    rising = new_on & ~prev & active
    debounced[:] = new_on.to(dtype=debounced.dtype)
    return rising


def _reference_expected_contact(
    env: ManagerBasedRLEnv, command_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    command = env.command_manager.get_term(command_name)
    target_fn = getattr(command, "reference_contact_mask", None)
    confidence_fn = getattr(command, "reference_contact_confidence", None)
    if not callable(target_fn) or not callable(confidence_fn):
        raise RuntimeError(
            "sidecar contact rewards require raw motion sidecars; set reference_contact_events_manifest='auto'"
        )
    expected = target_fn().clamp(0.0, 1.0)
    confidence = confidence_fn().clamp(0.0, 1.0)
    if expected.ndim != 2 or expected.shape[-1] != 2:
        raise RuntimeError(
            f"reference_contact_mask expected (N, 2); got {tuple(expected.shape)}"
        )
    return (expected, confidence)


def _soft_actual_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg | None,
    *,
    force_threshold: float,
    force_soft_scale: float,
) -> torch.Tensor:
    if sensor_cfg is None:
        sensor_cfg = _DEFAULT_FOOT_SENSOR
    sensor_cfg = ensure_two_foot_entity(env, sensor_cfg, name="contact_forces")
    sensor = env.scene.sensors[sensor_cfg.name]
    raw = _stance_contact_confidence(
        sensor,
        sensor_cfg.body_ids,
        force_threshold,
        soft=True,
        force_soft_scale=force_soft_scale,
    )
    return remove_zero_force_sigmoid_tail(
        raw, force_threshold=force_threshold, force_soft_scale=force_soft_scale
    )


def foot_sidecar_stance_support_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
    ),
    command_name: str = "motion",
    support_eps: float = 0.02,
    force_threshold: float = 15.0,
    sole_z_offset: float = -0.035,
    max_support_height_error: float = 0.04,
    force_soft_scale: float = 5.0,
    support_soft_scale: float | None = None,
    normalize_over_legal_actual_contact: bool = False,
) -> torch.Tensor:
    """Footprint support rate restricted to sidecar-legal contacts.

    Per foot, support only contributes when the raw sidecar expects contact
    **and** the robot is actually in contact.  The env scalar is the
    confidence-weighted mean of per-foot support over expected contact mass;
    frames with no expected contact return 0 (no free support farming in flight).
    The isolated OneSidedContact variant may instead normalize over legal
    actual contacts (current force norm > threshold). Missing support then
    does not dilute the other foot's quality; an empty set still scores zero.
    """
    asset_cfg = ensure_two_foot_entity(env, asset_cfg, name="robot")
    sensor_cfg = ensure_two_foot_entity(env, sensor_cfg, name="contact_forces")
    expected, confidence = _reference_expected_contact(env, command_name)
    _, _, support = _actual_stance_support_terms(
        env,
        sensor_cfg,
        left_height_scanner_cfg,
        right_height_scanner_cfg,
        asset_cfg,
        support_eps,
        force_threshold,
        sole_z_offset,
        max_support_height_error,
        force_soft_scale,
        support_soft_scale,
    )
    if normalize_over_legal_actual_contact:
        forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[
            :, sensor_cfg.body_ids
        ]
        actual = forces.norm(dim=-1) > force_threshold
        return _finite_sidecar_reward(
            legal_contact_support_mean(support, expected > 0.5, actual, confidence)
        )
    actual = _soft_actual_contact(
        env,
        sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
    )
    legal = expected * actual
    weight = confidence * expected
    numer = (support * legal * confidence).sum(dim=-1)
    denom = weight.sum(dim=-1)
    return _finite_sidecar_reward(
        torch.where(
            denom > 1e-06, numer / denom.clamp(min=1e-06), torch.zeros_like(denom)
        )
    )


def foot_ref_stance_gate(
    env: ManagerBasedRLEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Zero-weight curriculum gate: 1 when either foot has sidecar expected contact.

    Used with ``_conditioned_reward_score`` so support quality is measured only
    on reference-stance frames (flight frames do not dilute the score).
    """
    expected, _ = _reference_expected_contact(env, command_name)
    return _finite_sidecar_reward((expected > 0.5).any(dim=-1).to(dtype=torch.float32))


def _illegal_foot_contact_components(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-env costs ``(out_of_window, duration_shortfall, extra_rising)``.

    Updates island / debounce state once per env step and caches the three
    scalars so split RewTerms do not triple-advance the buffers.  Caching is
    keyed on ``env.common_step_counter``; if that attribute is absent (unit
    tests / bare calls), every invocation recomputes.
    """
    import math

    step_id = getattr(env, "common_step_counter", None)
    if step_id is not None:
        cached_step = getattr(env, _SIDECAR_ILLEGAL_CACHE_STEP, None)
        if cached_step is not None and int(cached_step) == int(step_id):
            return (
                getattr(env, _SIDECAR_ILLEGAL_CACHE_OUT),
                getattr(env, _SIDECAR_ILLEGAL_CACHE_DUR),
                getattr(env, _SIDECAR_ILLEGAL_CACHE_FRAG),
            )
    dt = float(env.step_dt)
    use_trace = bool(use_event_trace)
    if use_trace:
        tau = max(float(event_trace_tau_s), 0.001)
        rho = float(math.exp(-dt / tau))
    else:
        rho = 0.0
    expected, confidence = _reference_expected_contact(env, command_name)
    actual = _soft_actual_contact(
        env,
        sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
    )
    _ensure_sidecar_contact_state(env)
    prev_expected: torch.Tensor = getattr(env, _SIDECAR_PREV_EXPECTED)
    accum_actual: torch.Tensor = getattr(env, _SIDECAR_ACCUM_ACTUAL)
    accum_ref: torch.Tensor = getattr(env, _SIDECAR_ACCUM_REF)
    debounced: torch.Tensor = getattr(env, _SIDECAR_DEBOUNCED_ACTUAL)
    on_cnt: torch.Tensor = getattr(env, _SIDECAR_DEBOUNCE_ON_CNT)
    off_cnt: torch.Tensor = getattr(env, _SIDECAR_DEBOUNCE_OFF_CNT)
    rise_count: torch.Tensor = getattr(env, _SIDECAR_ISLAND_RISE_COUNT)
    z_frag: torch.Tensor = getattr(env, _SIDECAR_Z_FRAG)
    z_dur: torch.Tensor = getattr(env, _SIDECAR_Z_DUR)
    out_window = actual * (1.0 - expected) * confidence
    out_cost = out_window.mean(dim=-1)
    expected_on = expected > 0.5
    prev_on = prev_expected > 0.5
    rising = expected_on & ~prev_on
    falling = ~expected_on & prev_on
    tm = getattr(env, "termination_manager", None)
    if tm is not None:
        ended = (tm.terminated | tm.time_outs).to(dtype=torch.bool).view(-1, 1)
        falling = falling | expected_on & ended
    if bool(rising.any()):
        accum_actual[rising] = 0.0
        accum_ref[rising] = 0.0
        _clear_island_fragmentation_state(
            rising, debounced, on_cnt, off_cnt, rise_count
        )
    in_island = expected_on
    if bool(in_island.any()):
        accum_actual[in_island] = accum_actual[in_island] + actual[in_island] * dt
        accum_ref[in_island] = accum_ref[in_island] + dt
    want_on = actual > 0.5
    actual_rising = _update_debounced_contact(
        want_on,
        debounced,
        on_cnt,
        off_cnt,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        active=in_island,
    )
    extra_rising = actual_rising & (rise_count >= 1.0 - 1e-06)
    if bool(actual_rising.any()):
        rise_count[actual_rising] = rise_count[actual_rising] + 1.0
    frag_impulse = torch.where(extra_rising, confidence, torch.zeros_like(confidence))
    duration_impulse = torch.zeros_like(expected)
    valid_island = torch.zeros_like(expected_on)
    shortfall_event = torch.zeros_like(expected_on)
    if bool(falling.any()):
        valid_island = falling & (accum_ref > 1e-06)
        frac = (accum_actual / accum_ref.clamp(min=0.0001)).clamp(0.0, 2.0)
        shortfall = (float(min_duration_frac) - frac).clamp(min=0.0)
        duration_impulse = torch.where(
            valid_island, shortfall * confidence, duration_impulse
        )
        shortfall_event = valid_island & (shortfall > 1e-06)
        accum_actual[falling] = 0.0
        accum_ref[falling] = 0.0
        _clear_island_fragmentation_state(
            falling, debounced, on_cnt, off_cnt, rise_count
        )
    z_frag.mul_(rho).add_(frag_impulse)
    z_dur.mul_(rho).add_(duration_impulse)
    ep_expected = getattr(env, _SIDECAR_EP_EXPECTED_MASS)
    ep_legal = getattr(env, _SIDECAR_EP_LEGAL_MASS)
    ep_actual = getattr(env, _SIDECAR_EP_ACTUAL_MASS)
    ep_out = getattr(env, _SIDECAR_EP_OUT_MASS)
    ep_islands = getattr(env, _SIDECAR_EP_ISLANDS)
    ep_shortfall = getattr(env, _SIDECAR_EP_SHORTFALL_EVENTS)
    ep_extra = getattr(env, _SIDECAR_EP_EXTRA_RISING)
    ep_expected += expected.sum(dim=-1)
    ep_legal += (actual * expected).sum(dim=-1)
    ep_actual += actual.sum(dim=-1)
    ep_out += (actual * (1.0 - expected)).sum(dim=-1)
    ep_islands += valid_island.float().sum(dim=-1)
    ep_shortfall += shortfall_event.float().sum(dim=-1)
    ep_extra += extra_rising.float().sum(dim=-1)
    prev_expected[:] = expected_on.to(dtype=prev_expected.dtype)
    dur_cost = _finite_sidecar_reward(z_dur.mean(dim=-1).clamp(min=0.0))
    frag_cost = _finite_sidecar_reward(z_frag.mean(dim=-1).clamp(min=0.0))
    out_cost = _finite_sidecar_reward(out_cost.clamp(min=0.0))
    if step_id is not None:
        setattr(env, _SIDECAR_ILLEGAL_CACHE_STEP, int(step_id))
        setattr(env, _SIDECAR_ILLEGAL_CACHE_OUT, out_cost)
        setattr(env, _SIDECAR_ILLEGAL_CACHE_DUR, dur_cost)
        setattr(env, _SIDECAR_ILLEGAL_CACHE_FRAG, frag_cost)
    return (out_cost, dur_cost, frag_cost)


def illegal_out_of_window_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> torch.Tensor:
    """Sidecar-flight × robot-contact cost (mean over feet), non-negative."""
    out_cost, _, _ = _illegal_foot_contact_components(
        env,
        command_name=command_name,
        sensor_cfg=sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
        min_duration_frac=min_duration_frac,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        event_trace_tau_s=event_trace_tau_s,
        use_event_trace=use_event_trace,
    )
    return out_cost


def contact_duration_shortfall_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> torch.Tensor:
    """Stance-island duration shortfall cost (mean over feet), non-negative."""
    _, dur_cost, _ = _illegal_foot_contact_components(
        env,
        command_name=command_name,
        sensor_cfg=sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
        min_duration_frac=min_duration_frac,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        event_trace_tau_s=event_trace_tau_s,
        use_event_trace=use_event_trace,
    )
    return dur_cost


def extra_contact_rising_edge_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 15.0,
    force_soft_scale: float = 5.0,
    min_duration_frac: float = 0.7,
    debounce_on_steps: int = 2,
    debounce_off_steps: int = 2,
    event_trace_tau_s: float = 0.11,
    use_event_trace: bool = True,
) -> torch.Tensor:
    """Extra rising-edge / fragmentation cost (mean over feet), non-negative."""
    _, _, frag_cost = _illegal_foot_contact_components(
        env,
        command_name=command_name,
        sensor_cfg=sensor_cfg,
        force_threshold=force_threshold,
        force_soft_scale=force_soft_scale,
        min_duration_frac=min_duration_frac,
        debounce_on_steps=debounce_on_steps,
        debounce_off_steps=debounce_off_steps,
        event_trace_tau_s=event_trace_tau_s,
        use_event_trace=use_event_trace,
    )
    return frag_cost


def swing_clearance_gaussian_kernel(
    clearance_height: torch.Tensor,
    *,
    target_clearance: float | torch.Tensor,
    std: float,
) -> torch.Tensor:
    """One-sided positive kernel for actual swing-foot clearance.

    The requested clearance is a lower bound, rather than a height-tracking
    target: once the sole is at least ``target_clearance`` above the highest
    local terrain sample, the kernel is one. Below that bound it follows
    ``exp(-(ReLU(target-clearance)/std)^2)``. Actual-swing and ray-validity
    gates are intentionally left to the environment-facing reward.
    """
    target = torch.as_tensor(
        target_clearance, dtype=clearance_height.dtype, device=clearance_height.device
    )
    if bool((target < 0.0).any()):
        raise ValueError("target_clearance must be non-negative")
    if std <= 0.0:
        raise ValueError("std must be positive")
    clearance = torch.nan_to_num(
        clearance_height, nan=-1000.0, posinf=1000.0, neginf=-1000.0
    )
    error = torch.relu(target - clearance)
    return torch.exp(-torch.square(error / float(std)))


def sanitize_nonfinite(
    x: torch.Tensor,
    *,
    nan: float = 0.0,
    posinf: float = 1000000.0,
    neginf: float = -1000000.0,
) -> torch.Tensor:
    """Replace NaN/±Inf so downstream products cannot resurrect NaNs."""
    return torch.nan_to_num(
        x, nan=float(nan), posinf=float(posinf), neginf=float(neginf)
    )


def gated_sum(
    per_item: torch.Tensor, gate: torch.Tensor, *, max_penalty: float | None = None
) -> torch.Tensor:
    """Sum ``gate * per_item`` without ``0 * inf → NaN``.

    Inactive lanes are zeroed with ``where`` *before* scaling so PhysX force
    blow-ups cannot poison the batch through a zero gate.
    """
    per = sanitize_nonfinite(per_item, nan=0.0, posinf=1000000.0, neginf=0.0)
    g = sanitize_nonfinite(gate.to(dtype=per.dtype), nan=0.0, posinf=1.0, neginf=0.0)
    contrib = torch.where(g > 0.0, g * per, torch.zeros_like(per))
    loss = contrib.sum(dim=-1) if contrib.ndim > 1 else contrib
    if max_penalty is not None:
        loss = loss.clamp(max=float(max_penalty))
        return sanitize_nonfinite(loss, nan=0.0, posinf=float(max_penalty), neginf=0.0)
    return sanitize_nonfinite(loss, nan=0.0, posinf=0.0, neginf=0.0)


def footprint_support_fraction(
    terrain_z: torch.Tensor,
    *,
    support_eps: float,
    expected_sole_z: torch.Tensor | None = None,
    max_height_error: float | None = None,
    soft: bool = False,
    soft_scale: float | None = None,
) -> torch.Tensor:
    """Fraction of footprint rays supported near the first-contact plane.

    The highest finite terrain sample defines the horizontal sole plane that
    would make first contact. Missing rays and samples farther than
    ``support_eps`` below that plane are unsupported.

    With ``soft=True``, ray membership and the optional height gate become
    sigmoid soft-counts so small terrain noise does not flip the fraction.
    """
    if terrain_z.ndim < 2:
        raise ValueError("terrain_z must have a footprint-ray dimension")
    finite = torch.isfinite(terrain_z)
    top = (
        torch.where(finite, terrain_z, torch.full_like(terrain_z, -torch.inf))
        .max(dim=-1, keepdim=True)
        .values
    )
    if not soft:
        supported = finite & ((top - terrain_z).abs() < float(support_eps))
        fraction = supported.float().mean(dim=-1)
        if expected_sole_z is not None:
            if max_height_error is None:
                raise ValueError("max_height_error is required with expected_sole_z")
            if expected_sole_z.shape != terrain_z.shape[:-1]:
                raise ValueError(
                    f"Expected sole Z shape {terrain_z.shape[:-1]}, got {expected_sole_z.shape}"
                )
            height_ok = torch.isfinite(top.squeeze(-1)) & (
                (top.squeeze(-1) - expected_sole_z).abs() <= float(max_height_error)
            )
            fraction = fraction * height_ok.float()
        return fraction
    scale = max(
        float(soft_scale)
        if soft_scale is not None
        else max(0.25 * float(support_eps), 0.0001),
        0.0001,
    )
    safe_z = torch.where(finite, terrain_z, top.expand_as(terrain_z))
    depth = top - safe_z
    s_ray = torch.sigmoid((float(support_eps) - depth) / scale)
    s_ray = torch.where(finite, s_ray, torch.zeros_like(s_ray))
    has_top = torch.isfinite(top.squeeze(-1))
    fraction = s_ray.mean(dim=-1) * has_top.float()
    if expected_sole_z is not None:
        if max_height_error is None:
            raise ValueError("max_height_error is required with expected_sole_z")
        if expected_sole_z.shape != terrain_z.shape[:-1]:
            raise ValueError(
                f"Expected sole Z shape {terrain_z.shape[:-1]}, got {expected_sole_z.shape}"
            )
        expected_ok = torch.isfinite(expected_sole_z)
        err = (top.squeeze(-1) - expected_sole_z).abs()
        err_ok = torch.isfinite(err)
        h_scale = max(4.0 * scale, 0.02)
        safe_err = torch.where(err_ok, err, torch.zeros_like(err)).clamp(max=1000.0)
        g_h = torch.sigmoid((float(max_height_error) - safe_err) / h_scale)
        g_h = torch.where(has_top & expected_ok & err_ok, g_h, torch.zeros_like(g_h))
        fraction = fraction * g_h
    return sanitize_nonfinite(fraction, nan=0.0, posinf=1.0, neginf=0.0)


def unsupported_touchdown_binary_loss(
    support: torch.Tensor, gate: torch.Tensor, *, min_support: float = 1.0
) -> torch.Tensor:
    """Binary touchdown pulse for a gated foot below ``min_support``."""
    if not 0.0 < float(min_support) <= 1.0:
        raise ValueError(f"min_support must lie in (0, 1]; got {min_support}")
    support = sanitize_nonfinite(support, nan=0.0, posinf=1.0, neginf=0.0).clamp(
        0.0, 1.0
    )
    incomplete = (support < float(min_support)).to(dtype=torch.float32)
    return gated_sum(incomplete, gate)


def feet_stumble_loss(
    forces_w: torch.Tensor, *, ratio: float = 3.0, min_xy_force: float = 1.0
) -> torch.Tensor:
    """Count feet with ``‖F_xy,i‖ > ratio |F_z,i|``.

    ``forces_w`` is ``(N, N_f, 3)``. Output is ``(N,)`` in ``{0, …, N_f}``.
    ``min_xy_force`` ignores PhysX jitter (``0 > 0`` is already false; a 1 N
    floor drops sub-Newton swing residuals without changing real riser hits).
    """
    forces = sanitize_nonfinite(forces_w, nan=0.0, posinf=1000000.0, neginf=-1000000.0)
    force_xy = torch.linalg.norm(forces[..., :2], dim=-1)
    force_z = forces[..., 2].abs()
    hit = (force_xy > float(ratio) * force_z) & (force_xy > float(min_xy_force))
    return hit.float().sum(dim=-1)


def legal_contact_support_mean(support, expected, actual, confidence):
    """Average support quality over legal contacts."""
    legal = expected.bool() & actual.bool()
    weight = torch.where(legal, confidence, torch.zeros_like(confidence))
    numer = (torch.where(legal, support, torch.zeros_like(support)) * weight).sum(-1)
    denom = weight.sum(-1)
    return torch.where(
        denom > 1e-06, numer / denom.clamp_min(1e-06), torch.zeros_like(denom)
    )
