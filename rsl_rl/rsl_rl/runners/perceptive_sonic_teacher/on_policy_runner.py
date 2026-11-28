# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""On-policy runner for Perceptive SONIC Teacher policies.

The runner builds policy storage in residual action space and converts residuals
to joint targets before stepping the environment.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Any, cast

import torch

from rsl_rl.algorithms import PerceptiveSonicTeacherPPO  # noqa: F401
from rsl_rl.algorithms.perceptive_sonic_teacher.grouped_gae_ppo import (  # noqa: F401
    PerceptiveSonicTeacherGroupedGAEPPO,
)
from rsl_rl.env import VecEnv
from rsl_rl.modules import PerceptiveSonicTeacherActorCritic  # noqa: F401
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import (
    is_arm_joint,
    is_leg_joint,
    is_waist_joint,
    resolve_delta_a_policy_dim,
)
from rsl_rl.modules.perceptive_sonic_teacher.losses import compute_flat_mask
from rsl_rl.modules.perceptive_sonic_teacher.residual import apply_latent_residual
from rsl_rl.modules.perceptive_sonic_teacher.utils import (
    assemble_perceptive_obs_dict,
    flatten_perceptive_obs,
    perceptive_obs_flat_dim,
    resolve_perceptive_obs_cfg,
)
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

# Keep the global event signals used by the rollout diagnostics.
_EVENT_TB_KEEP = frozenset(
    {
        "correction_active_mask",
        "xy_correction_achieved_ratio",
        "touchdown_target_error",
        "touchdown_support_advantage",
        "target_correction_norm",
        "flight_duration_ref",
        "flight_duration_actual",
        "touchdown_time_error",
        "reference_confidence",
        "target_need",
        "cmd_residual_xy_norm",
        "correction_error_2d",
        "contact_pred_rho_expected",
        "contact_pred_unsafe_actual",
    }
)


def _smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Finite smooth ramp for terrain-dependent weights."""
    t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t)


def _kb_v3_foot_credit_from_sole_repair(
    feet: torch.Tensor,
    elevation: torch.Tensor,
    flight: torch.Tensor,
) -> torch.Tensor:
    """L/R relevance credit from repaired-minus-raw sole deltas ``(N, 2, 3)``."""
    common = elevation.reshape(-1, 1)
    xy = torch.linalg.vector_norm(feet[..., :2], dim=-1)
    rel_z = feet[..., 2] - common
    xy_capped = 0.12 * torch.tanh(xy / 0.12)
    z_capped = 0.20 * torch.tanh(rel_z.abs() / 0.20)
    metric = torch.sqrt((xy_capped / 0.05).square() + (z_capped / 0.10).square())
    geom = 0.15 + 0.85 * _smoothstep(metric, 0.25, 1.25)
    elev = _smoothstep(elevation.abs(), 0.04, 0.16)
    other_geom = torch.stack((geom[:, 1], geom[:, 0]), dim=-1)
    stance = (
        0.30 + 0.35 * torch.maximum(other_geom, elev[:, None]) + 0.15 * geom
    ).clamp(0.30, 0.80)
    return torch.where(flight, torch.maximum(geom, elev[:, None]), stance)


# Foot-only ClosedLoop ``control_intent`` (33-D): adapt6 + track6 + elev1 +
# event10 + next_td6 + valid1 + conf1 + stance_risk2.
_FOOTONLY_CONTROL_INTENT_DIM = 33
_FOOTONLY_EVENT_L_FLIGHT_IDX = 13
_FOOTONLY_EVENT_R_FLIGHT_IDX = 18
_FOOTONLY_TCRS_VALID_IDX = 29
_FOOTONLY_TCRS_CONF_IDX = 30
_FOOTONLY_STANCE_RISK_SLICE = slice(31, 33)


def _kb_v3_relevance_from_control_intent(intent: torch.Tensor) -> torch.Tensor | None:
    """Reconstruct the two leg relevance gates from ClosedLoop control intent.

    This is deliberately runner-side observation math: the environment owns the
    target-frame inputs, and PPO only receives the detached old-rollout label.
    The controls are clipped much wider than the gate's soft caps, so this has
    the same bounded geometry as ``_kb_tcrs_relevance_gates`` without asking
    the algorithm to read an Isaac environment or command buffer.
    """
    flat = intent.detach().float().reshape(intent.shape[0], -1)
    dim = int(flat.shape[-1])

    if dim == _FOOTONLY_CONTROL_INTENT_DIM:
        feet = flat[:, :6].reshape(-1, 2, 3)
        common_elev = feet[..., 2].mean(dim=-1)
        flight = torch.stack(
            (
                flat[:, _FOOTONLY_EVENT_L_FLIGHT_IDX] > 0.5,
                flat[:, _FOOTONLY_EVENT_R_FLIGHT_IDX] > 0.5,
            ),
            dim=-1,
        )
        credit = _kb_v3_foot_credit_from_sole_repair(feet, common_elev, flight)
        quality = flat[:, _FOOTONLY_TCRS_VALID_IDX].clamp(0.0, 1.0) * flat[
            :, _FOOTONLY_TCRS_CONF_IDX
        ].clamp(0.0, 1.0)
        terrain_gate = quality[:, None] * credit
        stance_risk = flat[:, _FOOTONLY_STANCE_RISK_SLICE].clamp(0.0, 1.0)
        return torch.maximum(terrain_gate, stance_risk)

    if dim < 37:
        return None

    repair = flat[:, :9].reshape(-1, 3, 3)
    common_z = repair[..., 2].median(dim=-1).values
    feet = repair[:, 1:, :]
    flight = torch.stack((flat[:, 19] > 0.5, flat[:, 24] > 0.5), dim=-1)
    credit = _kb_v3_foot_credit_from_sole_repair(feet, common_z, flight)
    quality = flat[:, 35].clamp(0.0, 1.0) * flat[:, 36].clamp(0.0, 1.0)
    terrain_gate = quality[:, None] * credit
    # Weak stance support or sliding releases the identity weight.
    if dim >= 39:
        stance_risk = flat[:, 37:39].clamp(0.0, 1.0)
        return torch.maximum(terrain_gate, stance_risk)
    return terrain_gate


def _waist_rp_authority_gate_from_control_intent(
    intent: torch.Tensor,
    relative_tilt: torch.Tensor | None = None,
    *,
    tilt_lo: float = 0.30,
    tilt_hi: float = 0.45,
) -> torch.Tensor | None:
    """Scalar waist roll/pitch authority in ``[0, 1]`` (not the 2-D foot TCRS gate).

    High authority (release SONIC identity) when either foot stance-risk is high
    or the robot tips relative to raw motion anchor gravity.  Low authority keeps
    waist residuals near zero on calm upright states.
    """
    flat = intent.detach().float().reshape(intent.shape[0], -1)
    dim = int(flat.shape[-1])
    if dim == _FOOTONLY_CONTROL_INTENT_DIM:
        stance_risk = flat[:, _FOOTONLY_STANCE_RISK_SLICE].clamp(0.0, 1.0).amax(dim=-1)
    elif dim >= 39:
        stance_risk = flat[:, 37:39].clamp(0.0, 1.0).amax(dim=-1)
    else:
        return None
    if relative_tilt is not None:
        tilt = relative_tilt.detach().float().reshape(-1)
        if tilt.shape[0] != flat.shape[0]:
            raise ValueError(
                "relative_tilt batch mismatch: "
                f"{tuple(tilt.shape)} vs intent {flat.shape[0]}"
            )
        tilt_gate = _smoothstep(tilt.clamp(min=0.0), float(tilt_lo), float(tilt_hi))
    else:
        tilt_gate = torch.zeros(flat.shape[0], device=flat.device, dtype=flat.dtype)
    return torch.maximum(stance_risk, tilt_gate).clamp(0.0, 1.0).unsqueeze(-1)


def _relative_tilt_from_env(env) -> torch.Tensor | None:
    """Read per-env ``d_g`` published by ``relative_upright_cost`` when present."""
    store = getattr(env, "_r3a_reward_diagnostics", None) or {}
    pair = store.get("tilt/relative_tilt")
    if isinstance(pair, tuple) and len(pair) >= 1 and torch.is_tensor(pair[0]):
        return pair[0].detach().float().reshape(-1)
    return None


def _cfg_std_to_tensor(
    value: Any,
    like: torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    """Scalar or length-matching vector → tensor on ``like`` device/dtype."""
    n = int(like.numel())
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{name} length {len(value)} != action dim {n}")
        return torch.tensor(
            [float(v) for v in value], dtype=like.dtype, device=like.device
        )
    return float(value) * torch.ones_like(like)


def _cfg_std_cap_active(value: Any) -> bool:
    """Whether an upper std clamp is enabled (scalar <=0 disables; vectors always on)."""
    if isinstance(value, (list, tuple)):
        return True
    return float(value) > 0.0


def _resolve_latent_action_dim(policy_cfg: dict) -> int:
    """``max_num_tokens * num_fsq_levels`` (= SONIC ``token_total_dim``)."""
    sonic_cfg = policy_cfg.get("sonic_module_cfg") or {}
    max_tokens = int(sonic_cfg.get("max_num_tokens", 2))
    token_dim = int(sonic_cfg.get("num_fsq_levels", sonic_cfg.get("token_dim", 32)))
    return max_tokens * token_dim


def _resolve_policy_action_dim(policy_cfg: dict, joint_dim: int) -> int:
    """PPO action dim: latent (Δh), active joints (Δa), or full joints (absolute_a)."""
    mode = str(policy_cfg.get("residual_mode", "delta_h")).strip().lower()
    if mode == "delta_a":
        return resolve_delta_a_policy_dim(
            joint_dim,
            joint_group=policy_cfg.get("delta_a_joint_group"),
            active_joint_names=policy_cfg.get("delta_a_active_joint_names"),
        )
    if mode == "absolute_a":
        return int(joint_dim)
    if mode != "delta_h":
        raise ValueError(
            f"Unknown residual_mode={mode!r} (expected delta_h|delta_a|absolute_a)"
        )
    return _resolve_latent_action_dim(policy_cfg)


class _DeltaHToJointEnv:
    """Proxy: PPO passes ``Δh``; Isaac Lab receives joint targets."""

    def __init__(
        self,
        env: VecEnv,
        convert_fn,
        buffer_env=None,
        on_step_end=None,
        rewrite_step_fn=None,
        optimization_labels_fn=None,
        on_action=None,
    ):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_convert_fn", convert_fn)
        object.__setattr__(self, "_buffer_env", buffer_env)
        object.__setattr__(self, "_on_step_end", on_step_end)
        object.__setattr__(self, "_rewrite_step_fn", rewrite_step_fn)
        object.__setattr__(self, "_optimization_labels_fn", optimization_labels_fn)
        object.__setattr__(self, "_on_action", on_action)

    def step(self, actions: torch.Tensor):
        joints = self._convert_fn(actions)
        on_action = object.__getattribute__(self, "_on_action")
        if callable(on_action):
            on_action(joints)  # current sampled/composed action, BEFORE env.step
        # Attribute each stored transition to the terrain level on which its
        # action/reward was generated.  Capture before ``env.step`` because an
        # episode reset may promote/demote a done environment during that call.
        terrain_levels = None
        buffer_env = object.__getattribute__(self, "_buffer_env")
        terrain = getattr(getattr(buffer_env, "scene", None), "terrain", None)
        levels = getattr(terrain, "terrain_levels", None)
        if torch.is_tensor(levels):
            terrain_levels = levels.detach().clone()
        labels_fn = object.__getattribute__(self, "_optimization_labels_fn")
        optimization_labels = labels_fn() if callable(labels_fn) else {}
        obs, rewards, dones, infos = self._env.step(joints.to(self._env.device))
        if terrain_levels is not None:
            infos["optimization_terrain_level"] = terrain_levels
        if isinstance(optimization_labels, dict):
            infos.update(optimization_labels)
        rewrite = object.__getattribute__(self, "_rewrite_step_fn")
        if rewrite is not None:
            rewards, infos = rewrite(rewards, dones, infos)
        if self._on_step_end is not None:
            self._on_step_end(dones)
        return obs, rewards, dones, infos

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_env", "_convert_fn"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)


class PerceptiveSonicTeacherOnPolicyRunner(OnPolicyRunner):
    """Teacher runner: Δh PPO actions + joint decode for the simulator."""

    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"
    ):
        obs, extras = self._get_observations(env)
        train_cfg = dict(train_cfg)
        policy_cfg = dict(train_cfg["policy"])
        alg_cfg = dict(train_cfg["algorithm"])

        sonic_checkpoint = policy_cfg.pop("sonic_checkpoint", None)
        sonic_version = policy_cfg.pop("sonic_ckpt_version", "sonic_release")
        if sonic_version != "sonic_release":
            raise ValueError("This release supports the SONIC release checkpoint only")
        print(f"[INFO] SONIC ckpt version={sonic_version} path={sonic_checkpoint}")
        self._sonic_ckpt_version = sonic_version
        self._motion_resample_interval = int(
            train_cfg.get("motion_resample_interval", 250)
        )

        extras.setdefault("observations", {})
        extras["observations"].setdefault("policy", obs)

        self._perceptive_obs_cfg = resolve_perceptive_obs_cfg(policy_cfg, extras)
        policy_cfg["perceptive_obs_cfg"] = dict(self._perceptive_obs_cfg)
        policy_cfg.setdefault("residual_scale", self._perceptive_obs_cfg.residual_scale)

        self._flat_height_var_threshold = float(
            alg_cfg.get("flat_height_var_threshold", 1.0e-4)
        )
        self._flat_identity_gate_mode = str(
            alg_cfg.get("flat_identity_gate_mode", "local_dh")
        )
        self._flat_local_flat_dh = float(alg_cfg.get("flat_local_flat_dh", 0.05))
        self._flat_local_hard_dh = float(alg_cfg.get("flat_local_hard_dh", 0.20))
        self._flat_local_crop_x_back = alg_cfg.get("flat_local_crop_x_back", None)
        self._flat_local_crop_x_front = alg_cfg.get("flat_local_crop_x_front", None)
        self._flat_local_crop_y_half_width = alg_cfg.get(
            "flat_local_crop_y_half_width", None
        )
        self._pending_flat_mask: torch.Tensor | None = None
        self._flat_mask_for_transition: torch.Tensor | None = None
        # R4 constrained PPO: strip these terms from GAE reward; expose raw costs.
        self._constraint_term_names: list[str] = [
            str(n) for n in (alg_cfg.get("constraint_names") or [])
        ]
        self._foothold_reward_terms: list[str] = [
            str(n) for n in (alg_cfg.get("foothold_reward_terms") or [])
        ]
        self._safety_reward_terms: list[str] = [
            str(n) for n in (alg_cfg.get("safety_reward_terms") or [])
        ]
        self._grouped_extra_term_groups: list[list[str]] = []
        if self._foothold_reward_terms:
            self._grouped_extra_term_groups.append(list(self._foothold_reward_terms))
        if self._safety_reward_terms:
            overlap = set(self._foothold_reward_terms) & set(self._safety_reward_terms)
            if overlap:
                raise ValueError(
                    f"Terrain and safety GAE terms overlap: {sorted(overlap)}"
                )
            self._grouped_extra_term_groups.append(list(self._safety_reward_terms))

        for key in (
            "perceptive_obs_groups",
            "motion_ref_names",
            "motion_ref_dims",
            "sequence_center_index",
            "proprio_term_dims",
        ):
            policy_cfg.pop(key, None)

        policy_cfg.setdefault("class_name", "PerceptiveSonicTeacherActorCritic")
        alg_cfg.setdefault("class_name", "PerceptiveSonicTeacherPPO")

        # Select the residual action space.
        self._joint_action_dim = int(env.num_actions)
        self._residual_mode = (
            str(policy_cfg.get("residual_mode", "delta_h")).strip().lower()
        )
        self._policy_action_dim = _resolve_policy_action_dim(
            policy_cfg, self._joint_action_dim
        )
        policy_cfg["num_joint_actions"] = self._joint_action_dim
        policy_cfg["residual_mode"] = self._residual_mode

        train_cfg["policy"] = policy_cfg
        train_cfg["algorithm"] = alg_cfg
        self._last_actor_obs = None
        self._last_rollout_infos = None
        self._contact_pred_a_sonic_hist = None
        self._contact_pred_delta_a_hist = None

        # OnPolicyRunner builds policy/storage with env.num_actions — temporarily
        # report the residual dim, then restore the joint dim for Isaac Lab.
        env.num_actions = self._policy_action_dim
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        env.num_actions = self._joint_action_dim

        policy = self.alg.policy
        residual_dim = int(getattr(policy, "num_actions", self._policy_action_dim))
        if residual_dim != self._policy_action_dim:
            raise RuntimeError(
                f"Residual action dim mismatch: cfg→{self._policy_action_dim}, policy→{residual_dim}"
            )
        if (
            getattr(policy, "num_joint_actions", self._joint_action_dim)
            != self._joint_action_dim
        ):
            raise RuntimeError(
                f"Joint action dim mismatch: env→{self._joint_action_dim}, "
                f"policy→{policy.num_joint_actions}"
            )

        if self._residual_mode == "delta_a":
            active_names = getattr(policy, "delta_a_active_joint_names", ())
            base = self._isaac_env()
            action_term = base.action_manager.get_term("JointPositionAction")
            action_joint_names = list(getattr(action_term, "_joint_names", ()))
            active_indices = getattr(
                policy.actor_module, "delta_a_active_indices", None
            )
            if (
                active_indices is None
                or len(action_joint_names) != self._joint_action_dim
            ):
                raise RuntimeError(
                    "Cannot verify Δa semantic joint order against JointPositionAction."
                )
            expected_active_names = [
                action_joint_names[int(i)]
                for i in active_indices.detach().cpu().tolist()
            ]
            if list(active_names) != expected_active_names:
                raise RuntimeError(
                    "Δa semantic joint-order mismatch: policy names/indices do not match "
                    f"JointPositionAction. policy={list(active_names)}, "
                    f"env={expected_active_names}"
                )
            locked = self._joint_action_dim - self._policy_action_dim
            lock_msg = (
                f"; active={self._policy_action_dim}/{self._joint_action_dim}"
                f" locked_arms_or_other={locked}"
                if locked
                else ""
            )
            if active_names:
                lock_msg += (
                    f" joints=[{', '.join(active_names[:3])}...]"
                    if len(active_names) > 3
                    else (f" joints=[{', '.join(active_names)}]")
                )
            print(
                f"[INFO] Teacher action space: PPO Δa dim={self._policy_action_dim}, "
                f"env joint dim={self._joint_action_dim} "
                f"(a = a_SONIC + λ·scatter(Δa); bypass FSQ for residual{lock_msg})"
            )
        elif self._residual_mode == "absolute_a":
            print(
                f"[INFO] Teacher action space: PPO absolute-a dim={self._policy_action_dim}, "
                f"env joint dim={self._joint_action_dim} "
                "(a = D_θ(z_sonic, S^p, c_terrain); encoders/FSQ frozen)"
            )
        else:
            print(
                f"[INFO] Teacher action space: PPO Δh dim={self._policy_action_dim}, "
                f"env joint dim={self._joint_action_dim} (decode via frozen SONIC)"
            )

        self._log_event_gru_init()

        if sonic_checkpoint:
            self.load_frozen_sonic_checkpoint(sonic_checkpoint)

        if self._motion_resample_interval > 0:
            print(
                f"[INFO] Motion batch resample every {self._motion_resample_interval} "
                "learning iterations (full catalog → GPU subset)."
            )

    def _isaac_env(self):
        env = self.env
        # Unwrap proxy / gym wrappers until the Isaac Lab env.
        for _ in range(8):
            if hasattr(env, "unwrapped") and env.unwrapped is not env:
                env = env.unwrapped
            elif hasattr(env, "_env"):
                env = env._env
            else:
                break
        return env

    def _delta_h_to_joints(self, residual: torch.Tensor) -> torch.Tensor:
        """Map PPO residual samples to joint targets for ``env.step``."""
        self._update_latent_reward_buffers(residual)
        policy = self.alg.policy
        if not hasattr(policy, "residual_to_joint_actions"):
            raise RuntimeError("Teacher policy missing residual_to_joint_actions().")
        joints = policy.residual_to_joint_actions(residual)
        return joints

    def _ensure_latent_reward_buffers(
        self,
        num_envs: int,
        meta_dim: int,
        full_dim: int,
        device: torch.device,
    ) -> None:
        """Allocate HOI-style meta-action / full-latent buffers on the Isaac env."""
        base = self._isaac_env()
        if (
            hasattr(base, "_last_meta_action")
            and base._last_meta_action.shape[0] == num_envs
            and base._last_meta_action.shape[1] == meta_dim
            and hasattr(base, "_full_latent")
            and base._full_latent.shape[1] == full_dim
        ):
            return
        base._last_meta_action = torch.zeros(num_envs, meta_dim, device=device)
        base._prev_meta_action = torch.zeros(num_envs, meta_dim, device=device)
        base._full_latent = torch.zeros(num_envs, full_dim, device=device)
        base._prev_full_latent = torch.zeros(num_envs, full_dim, device=device)

    def _update_latent_reward_buffers(self, residual: torch.Tensor) -> None:
        """Shift residual / post-FSQ token history for env-side rate penalties."""
        base = self._isaac_env()
        flat = residual.reshape(residual.shape[0], -1)
        last = self.alg.policy.get_last_forward_output()
        if self._residual_mode == "absolute_a":
            a_sonic = None if last is None else last.get("a_sonic")
            if (
                not torch.is_tensor(a_sonic)
                or a_sonic.reshape(a_sonic.shape[0], -1).shape != flat.shape
            ):
                raise RuntimeError(
                    "absolute_a residual-rate buffer requires aligned frozen SONIC action"
                )
            flat = flat - a_sonic.detach().reshape_as(flat)
        # full_latent stays FSQ(h̃) for Δh, or FSQ(h_ref) for Δa (frozen baseline token).
        full_dim = flat.shape[1]
        if last is not None and "h_ref" in last:
            full_dim = int(last["h_ref"].reshape(flat.shape[0], -1).shape[1])
        self._ensure_latent_reward_buffers(
            flat.shape[0], flat.shape[1], full_dim, flat.device
        )
        base._prev_meta_action.copy_(base._last_meta_action)
        base._last_meta_action.copy_(flat)

        if last is None or "h_ref" not in last:
            return
        with torch.no_grad():
            h_ref = last["h_ref"]
            mode = getattr(self, "_residual_mode", "delta_h")
            if mode in ("delta_a", "absolute_a"):
                # Joint-space policies: keep FSQ(h_ref) as the frozen token trace.
                z_flat = self.alg.policy.actor_module.sonic.quantize(h_ref).reshape(
                    flat.shape[0], -1
                )
            else:
                delta_h_shaped = residual.reshape_as(h_ref)
                scale = float(self.alg.policy.actor_module.residual_scale)
                h_tilde = apply_latent_residual(
                    h_ref, delta_h_shaped, residual_scale=scale
                )
                z_flat = self.alg.policy.actor_module.sonic.quantize(h_tilde).reshape(
                    flat.shape[0], -1
                )
        if z_flat.shape[1] == base._full_latent.shape[1]:
            base._prev_full_latent.copy_(base._full_latent)
            base._full_latent.copy_(z_flat)

    def _clear_latent_reward_buffers(self, dones: torch.Tensor) -> None:
        """Clear latent reward history when an episode ends."""
        if dones is None:
            return
        base = self._isaac_env()
        if not hasattr(base, "_last_meta_action"):
            return
        reset_ids = dones.view(-1).nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() == 0:
            return
        base._prev_meta_action[reset_ids] = 0.0
        base._last_meta_action[reset_ids] = 0.0
        base._prev_full_latent[reset_ids] = 0.0
        base._full_latent[reset_ids] = 0.0
        speed_ema = getattr(base, "_perceptive_sonic_low_xy_speed_ema", None)
        if speed_ema is not None and speed_ema.shape[0] == base.num_envs:
            speed_ema[reset_ids] = 0.0
        ref_speed_ema = getattr(base, "_perceptive_sonic_low_ref_xy_speed_ema", None)
        if ref_speed_ema is not None and ref_speed_ema.shape[0] == base.num_envs:
            ref_speed_ema[reset_ids] = 0.0

    def _rewrite_constrained_step(self, rewards, dones, infos):
        """R4: objective-only reward for GAE + raw constraint costs for Lagrange.

        Isaac Lab ``_step_reward`` stores ``func * weight`` (already /dt-normalized).
        Total env reward is ``Σ func * weight * dt``. We subtract constraint
        contributions and expose ``C = func`` (non-negative hinge / penalty raw).
        """
        del dones  # unused; kept for callback signature symmetry
        if not self._constraint_term_names:
            return rewards, infos

        base = self._isaac_env()
        rm = getattr(base, "reward_manager", None)
        if rm is None or not hasattr(rm, "_step_reward"):
            return rewards, infos

        dt = float(getattr(base, "step_dt", getattr(base, "dt", 1.0)))
        names = list(rm._term_names)
        weights = [float(cfg.weight) for cfg in rm._term_cfgs]
        step_reward = rm._step_reward  # (N, T_terms) = func * weight
        name_to_idx = {n: i for i, n in enumerate(names)}

        costs = []
        constraint_contrib = torch.zeros_like(rewards)
        for cname in self._constraint_term_names:
            if cname not in name_to_idx:
                raise RuntimeError(
                    f"Constraint term {cname!r} not in reward manager. "
                    f"Available: {names}"
                )
            idx = name_to_idx[cname]
            w = weights[idx]
            weighted = step_reward[:, idx]
            # Contribution to env reward buffer: func * weight * dt
            constraint_contrib = constraint_contrib + weighted * dt
            if abs(w) < 1e-12:
                raw = torch.zeros_like(weighted)
            else:
                raw = weighted / w
            costs.append(raw.clamp_min(0.0))

        objective = rewards - constraint_contrib
        cost_mat = torch.stack(costs, dim=-1)
        if infos is None:
            infos = {}
        infos["objective_rewards"] = objective
        infos["constraint_costs"] = cost_mat
        # PPO GAE should optimize the objective only.
        return objective, infos

    def _rewrite_step(self, rewards, dones, infos):
        if self._constraint_term_names:
            rewards, infos = self._rewrite_constrained_step(rewards, dones, infos)
        if self._grouped_extra_term_groups:
            rewards, infos = self._attach_grouped_rewards(rewards, dones, infos)
        return rewards, infos

    def _attach_grouped_rewards(self, rewards, dones, infos):
        """Weighted env-term sums for extra GAE heads (terrain, optional safety)."""
        del dones
        base = self._isaac_env()
        rm = getattr(base, "reward_manager", None)
        if rm is None or not hasattr(rm, "_step_reward"):
            return rewards, infos
        dt = float(getattr(base, "step_dt", getattr(base, "dt", 1.0)))
        names = list(rm._term_names)
        name_to_idx = {n: i for i, n in enumerate(names)}
        step_reward = rm._step_reward
        cols = []
        for terms in self._grouped_extra_term_groups:
            acc = torch.zeros_like(rewards)
            for term in terms:
                if term not in name_to_idx:
                    raise RuntimeError(
                        f"Grouped GAE term {term!r} not in reward manager. Available: {names}"
                    )
                acc = acc + step_reward[:, name_to_idx[term]] * dt
            cols.append(acc.reshape(-1))
        if infos is None:
            infos = {}
        infos["grouped_rewards"] = torch.stack(cols, dim=-1)
        infos["foothold_rewards"] = cols[0]
        return rewards, infos

    def _resample_motion_batch(self) -> bool:
        base = self._isaac_env()
        if not hasattr(base, "command_manager"):
            return False
        try:
            cmd = base.command_manager.get_term("motion")
        except Exception:  # noqa: BLE001
            return False
        motion_lib = getattr(cmd, "motion_lib", None)
        if motion_lib is None:
            return False

        max_n = int(getattr(cmd, "max_num_load_motions", min(base.num_envs, 1024)))
        family_reload = getattr(cmd, "resample_family_weighted_motion_batch", None)
        reloaded = (
            family_reload(max_num_seqs=max_n)
            if callable(family_reload)
            else motion_lib.load_motions_for_training(max_num_seqs=max_n)
        )
        if not reloaded:
            return False

        sampler = getattr(cmd, "motion_family_sampler", None)
        if sampler is not None and getattr(self, "writer", None) is not None:
            step = int(getattr(self, "current_learning_iteration", 0))
            for family, count in sampler.last_histogram.items():
                self.writer.add_scalar(
                    f"MotionFamilyBatch/{family}", count / max_n, step
                )

        # New packed motion tensors invalidate prior motion_ids / time indices.
        # Re-bind before reset so any reset-time motion lookup cannot OOB.
        n_loaded = int(getattr(motion_lib, "_num_motions", 0))
        if n_loaded <= 0:
            return False
        device = cmd.motion_ids.device
        num_envs = int(cmd.motion_ids.shape[0])
        cmd.motion_ids = torch.randint(
            0, n_loaded, (num_envs,), device=device, dtype=torch.long
        )
        cmd.time_steps.zero_()
        cmd.motion_start_time_steps.zero_()
        cmd.motion_num_steps = motion_lib.get_motion_num_steps(cmd.motion_ids)

        # Rollout may have left inference tensors on commands / articulations /
        # sensors. Clone them before reset so inplace writes are legal.
        for term in base.command_manager._terms.values():
            self._materialize_inference_attrs(term)
            metrics = getattr(term, "metrics", None)
            if isinstance(metrics, dict):
                for key, val in list(metrics.items()):
                    if torch.is_tensor(val):
                        metrics[key] = val.clone()
        self._materialize_env_for_reset(base)

        suppress_failure = getattr(
            cmd, "suppress_adaptive_failure_attribution_once", None
        )
        if callable(suppress_failure):
            suppress_failure()
        with torch.no_grad():
            real = (
                self.env._env if isinstance(self.env, _DeltaHToJointEnv) else self.env
            )
            real.reset()
        # Drop hard-pair history after reset so the new GPU subset starts empty;
        # dying-episode scores above must not leave unreachable pre-reload keys.
        clear_hp = getattr(cmd, "clear_hard_pair_buffer_on_motion_reload", None)
        if callable(clear_hp):
            clear_hp()
        # Env reset does not touch the live GRU. Clear it here and sync the
        # motion-id tracker so the first act of the new chunk does not mix old
        # hidden with new clips, and so process_env_step does not wipe the
        # fresh hidden on a false "clip changed" edge.
        self._reset_event_gru_after_admin_reset()
        n_unique = int(getattr(motion_lib, "_num_unique_motions", -1))
        n_loaded = int(getattr(motion_lib, "_num_motions", -1))
        print(
            f"[INFO] Resampled motion batch: loaded={n_loaded} / catalog={n_unique} "
            f"(max_num_load_motions={max_n})"
        )
        return True

    def _reset_event_gru_after_admin_reset(self) -> None:
        """Zero Event-GRU hidden after a runner-owned ``env.reset()`` (not a PPO done)."""
        policy = getattr(getattr(self, "alg", None), "policy", None)
        if policy is not None and hasattr(policy, "rssm"):
            self._materialize_inference_attrs(policy)
            policy.reset()
            return
        if policy is None or not getattr(policy, "is_recurrent", False):
            return
        policy.reset()
        alg = self.alg
        try:
            cmd = self._isaac_env().command_manager.get_term("motion")
            motion_ids = getattr(cmd, "motion_ids", None)
        except Exception:  # noqa: BLE001
            motion_ids = None
        if torch.is_tensor(motion_ids):
            alg._prev_motion_ids = motion_ids.detach().clone()

    @staticmethod
    def _materialize_inference_attrs(obj: Any) -> None:
        """Clone inference-mode tensor attributes on ``obj`` in-place."""
        if obj is None or not hasattr(obj, "__dict__"):
            return
        for name, val in list(vars(obj).items()):
            if torch.is_tensor(val) and val.is_inference():
                setattr(obj, name, val.clone())

    def _materialize_env_for_reset(self, env: Any) -> None:
        """Materialize Isaac env buffers tainted by ``torch.inference_mode`` rollouts."""
        self._materialize_inference_attrs(env)
        scene = getattr(env, "scene", None)
        if scene is None:
            return
        articulations = getattr(scene, "articulations", None) or {}
        for asset in articulations.values():
            self._materialize_inference_attrs(asset)
            self._materialize_inference_attrs(getattr(asset, "data", None))
            self._materialize_inference_attrs(getattr(asset, "_data", None))
        sensors = getattr(scene, "sensors", None) or {}
        for sensor in sensors.values():
            self._materialize_inference_attrs(sensor)
            self._materialize_inference_attrs(getattr(sensor, "data", None))
            self._materialize_inference_attrs(getattr(sensor, "_data", None))

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        """Train with Δh→joint decode on every env step; optional motion resample."""
        if getattr(self.alg, "mean_smoothing_enabled", False):
            rewards_cfg = self._isaac_env().cfg.rewards
            for name in ("action_rate_l2", "residual_rate_low_ref_vel_xy"):
                term = getattr(rewards_cfg, name, None)
                if term is not None and float(term.weight) != 0:
                    raise ValueError(
                        f"Mean smoothing replaces {name}; disable that sampled-action reward first"
                    )
        interval = self._motion_resample_interval
        total = int(num_learning_iterations)
        self._learn_total_iterations = self.current_learning_iteration + total

        real_env = self.env
        if isinstance(real_env, _DeltaHToJointEnv):
            real_env = real_env._env
        proxy = _DeltaHToJointEnv(
            real_env,
            self._delta_h_to_joints,
            buffer_env=self._isaac_env(),
            on_step_end=self._clear_latent_reward_buffers,
            rewrite_step_fn=self._rewrite_step
            if (self._constraint_term_names or self._grouped_extra_term_groups)
            else None,
            optimization_labels_fn=self._optimization_rollout_labels,
            on_action=(
                self._record_rssm_pd_target
                if getattr(self.alg, "rssm_enabled", False)
                else self._record_current_raw_action_condition
                if getattr(self.alg, "action_conditioned_prediction", False)
                else None
            ),
        )

        def _run_chunk(n_iters: int, randomize: bool) -> None:
            self.env = proxy
            # Parent wraps rollouts in ``torch.inference_mode()``, which marks
            # newly allocated / reassigned scene buffers as inference tensors.
            # Those then break motion-batch ``env.reset()``. ``no_grad`` disables
            # autograd the same way without the inference-tensor taint.
            _orig_inference_mode = torch.inference_mode

            def _no_grad_as_inference_mode(mode: bool = True):
                return torch.no_grad() if mode else contextlib.nullcontext()

            try:
                torch.inference_mode = _no_grad_as_inference_mode  # type: ignore[misc]
                super(PerceptiveSonicTeacherOnPolicyRunner, self).learn(
                    n_iters, init_at_random_ep_len=randomize
                )
            finally:
                torch.inference_mode = _orig_inference_mode  # type: ignore[misc]
                self.env = real_env

        if interval <= 0:
            _run_chunk(total, init_at_random_ep_len)
            return

        remaining = total
        first = True
        randomize = init_at_random_ep_len
        while remaining > 0:
            if not first:
                self._resample_motion_batch()
            first = False
            chunk = min(interval, remaining)
            _run_chunk(chunk, randomize)
            randomize = False
            remaining -= chunk
            # The upstream runner stores the *last completed iteration index*
            # (``start + chunk - 1``), whereas its next ``learn()`` call treats
            # ``current_learning_iteration`` as the next start index.  Advance
            # only between chunks so periodic motion-batch reloads neither
            # repeat a learning iteration nor overwrite its TB/checkpoint step.
            # Keep the final value unchanged to preserve the usual RSL-RL
            # checkpoint convention (e.g. a two-iteration run ends at model_1).
            if remaining > 0:
                self.current_learning_iteration += 1

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        locs = dict(locs)
        total = getattr(self, "_learn_total_iterations", None)
        if total is not None:
            locs["tot_iter"] = int(total)
            locs["num_learning_iterations"] = int(total) - int(
                locs.get("start_iter", 0)
            )
        out = super().log(locs, width=width, pad=pad)
        it = int(locs["it"])
        writer = getattr(self, "writer", None)
        if writer is not None:
            loss_dict = locs.get("loss_dict") or {}
            for key, value in loss_dict.items():
                if str(key).startswith("Intent/"):
                    writer.add_scalar(str(key), float(value), it)
        self._log_action_std_groups(it)
        self._log_optimization_diagnostics(it)
        self._log_authority_static_table(it)
        self._log_compact_residual_authority(it)
        self._log_waist_group_diagnostics(it)
        self._log_r3a_reward_diagnostics(it)
        self._log_event_gru_diagnostics(it)
        if getattr(self, "writer", None) is not None:
            boundary = self._motion_resample_interval > 0 and (
                it > 0 and it % self._motion_resample_interval == 0
            )
            self.writer.add_scalar(
                "Diagnostics/motion_resample_boundary", float(boundary), it
            )
        return out

    def _log_optimization_diagnostics(self, it: int) -> None:
        """Emit compact per-joint PPO mechanics outside the generic ``Loss/*``."""
        writer = getattr(self, "writer", None)
        if writer is None:
            return
        diagnostics = getattr(self.alg, "_last_optimization_diagnostics", None)
        if not isinstance(diagnostics, dict):
            return
        names = list(getattr(self.alg.policy, "delta_a_active_joint_names", ()) or ())
        vector_specs = {
            "std_per_joint": "Optimization/std/std_per_joint",
            "logstd_grad_surrogate_per_joint": "Optimization/std/logstd_grad_surrogate_per_joint",
            "logstd_grad_entropy_per_joint": "Optimization/std/logstd_grad_entropy_per_joint",
            "delta_mu_abs_per_joint": "Optimization/mu/delta_mu_abs_per_joint",
            "delta_mu_over_std_per_joint": "Optimization/mu/delta_mu_over_std_per_joint",
            "kl_mu_per_joint": "Optimization/mu/kl_mu_per_joint",
        }
        for key, prefix in vector_specs.items():
            value = diagnostics.get(key)
            if not torch.is_tensor(value):
                continue
            values = value.detach().flatten()
            if len(names) != int(values.numel()):
                continue
            for name, scalar in zip(names, values, strict=True):
                writer.add_scalar(f"{prefix}/{name}", float(scalar.item()), it)
        for key in (
            "explained_variance",
            "advantage_std",
            "advantage_p90",
            "advantage_p99",
            "return_mean",
            "return_std",
            "return_p90",
            "return_p99",
            "critic_target_std",
        ):
            value = diagnostics.get(key)
            if isinstance(value, (float, int)):
                prefix = (
                    "Optimization/return"
                    if key.startswith("return_")
                    else "Optimization/value"
                )
                writer.add_scalar(f"{prefix}/{key}", float(value), it)
        exclude_frac = diagnostics.get("tcrs_train_exclude_fraction")
        if isinstance(exclude_frac, (float, int)):
            writer.add_scalar(
                "Optimization/tcrs/train_exclude_fraction", float(exclude_frac), it
            )
        try:
            cmd = self._isaac_env().command_manager.get_term("motion")
            consume = getattr(cmd, "consume_tcrs_hotpath_profile", None)
            if callable(consume):
                hotpath_profile = consume()
                if isinstance(hotpath_profile, dict):
                    for key, value in hotpath_profile.items():
                        if isinstance(value, (float, int)):
                            writer.add_scalar(
                                f"Optimization/tcrs_hotpath/{key}",
                                float(value),
                                it,
                            )
        except Exception:  # noqa: BLE001
            pass
        by_level = diagnostics.get("return_by_terrain_level")
        if isinstance(by_level, dict):
            for level, pair in by_level.items():
                if not isinstance(pair, tuple) or len(pair) != 2:
                    continue
                mean, std = pair
                writer.add_scalar(
                    f"Optimization/return/terrain_level_{int(level)}/mean",
                    float(mean),
                    it,
                )
                writer.add_scalar(
                    f"Optimization/return/terrain_level_{int(level)}/std",
                    float(std),
                    it,
                )
        for key in ("lr_floor_fraction_100", "lr_floor_fraction_500"):
            value = diagnostics.get(key)
            if isinstance(value, (float, int)):
                writer.add_scalar(f"Optimization/lr/{key}", float(value), it)
        for key in ("tcrs_mean_identity_gate", "tcrs_mean_identity_lambda"):
            value = diagnostics.get(key)
            if isinstance(value, (float, int)):
                writer.add_scalar(
                    f"Optimization/tcrs_mean_identity/{key}", float(value), it
                )
        for key in ("tcrs_waist_authority_gate", "tcrs_waist_identity_lambda"):
            value = diagnostics.get(key)
            if isinstance(value, (float, int)):
                writer.add_scalar(
                    f"Optimization/tcrs_waist_identity/{key}", float(value), it
                )
        perceptive_diag = getattr(self, "_perceptive_rollout_diag", None)
        if isinstance(perceptive_diag, dict):
            for key, (total, count) in perceptive_diag.items():
                if count:
                    writer.add_scalar(f"PerceptiveSonic/{key}", total / count, it)
            self._perceptive_rollout_diag = {}
        for key in (
            "minibatch_kl_mean",
            "minibatch_kl_max",
            "minibatch_kl_gt_0p02_fraction",
            "minibatch_kl_lt_0p005_fraction",
            "down_trigger_fraction",
            "up_trigger_fraction",
        ):
            value = diagnostics.get(key)
            if isinstance(value, (float, int)):
                writer.add_scalar(f"Optimization/adaptive_lr/{key}", float(value), it)
        for key, value in diagnostics.items():
            if not isinstance(value, (float, int)):
                continue
            if key.startswith("conditional_logstd_grad/"):
                writer.add_scalar(
                    f"Optimization/std_grad/{key.removeprefix('conditional_logstd_grad/')}",
                    float(value),
                    it,
                )
            elif key.startswith("conditional_sample_count/"):
                writer.add_scalar(
                    f"Optimization/std_grad_samples/{key.removeprefix('conditional_sample_count/')}",
                    float(value),
                    it,
                )

    @staticmethod
    def _waist_axis_token(joint_name: str) -> str | None:
        """Map ``waist_{yaw,roll,pitch}_joint`` → axis token; else ``None``."""
        if "waist_yaw" in joint_name:
            return "yaw"
        if "waist_roll" in joint_name:
            return "roll"
        if "waist_pitch" in joint_name:
            return "pitch"
        return None

    def _log_waist_group_diagnostics(self, it: int) -> None:
        """Grouped waist Δa / tilt dashboard (LegsWaist runs and any waist-active Δa).

        Emits under ``Waist/*``:
          - per-axis μ_abs / std / kl_mu / delta_mu_abs / delta_mu_over_std
          - legs vs waist μ_abs
          - relative_tilt mean/p90/p99 (from reward diagnostics when present)
          - bad_orientation step rate
          - tilt-conditioned waist μ_abs (high vs low relative tilt) to check
            whether roll/pitch grow with tip while yaw tracks motion.
        """
        writer = getattr(self, "writer", None)
        if writer is None or self._residual_mode != "delta_a":
            return
        policy = self.alg.policy
        names = list(getattr(policy, "delta_a_active_joint_names", ()) or ())
        waist_idx = {
            axis: i
            for i, name in enumerate(names)
            if (axis := self._waist_axis_token(name)) is not None
        }
        if not waist_idx:
            return

        leg_idx = [i for i, n in enumerate(names) if is_leg_joint(n)]
        all_waist_idx = list(waist_idx.values())

        # --- PPO update vectors (std / KL_μ / Δμ) ---
        diagnostics = getattr(self.alg, "_last_optimization_diagnostics", None)
        if isinstance(diagnostics, dict):
            vector_map = {
                "std": "std_per_joint",
                "kl_mu": "kl_mu_per_joint",
                "delta_mu_abs": "delta_mu_abs_per_joint",
                "delta_mu_over_std": "delta_mu_over_std_per_joint",
            }
            for short, key in vector_map.items():
                value = diagnostics.get(key)
                if not torch.is_tensor(value):
                    continue
                values = value.detach().flatten()
                if int(values.numel()) != len(names):
                    continue
                for axis, i in waist_idx.items():
                    writer.add_scalar(
                        f"Waist/{axis}/{short}", float(values[i].item()), it
                    )
                writer.add_scalar(
                    f"Waist/group/{short}",
                    float(values[all_waist_idx].mean().item()),
                    it,
                )

        # Policy std parameter (mirrors std/waist_* but per axis).
        std_t = None
        if getattr(policy, "noise_std_type", "scalar") == "scalar" and hasattr(
            policy, "std"
        ):
            std_t = policy.std.detach().flatten()
        elif getattr(policy, "noise_std_type", None) == "log" and hasattr(
            policy, "log_std"
        ):
            std_t = policy.log_std.detach().exp().flatten()
        if std_t is not None and int(std_t.numel()) == len(names):
            if hasattr(policy, "_min_noise_std"):
                std_t = torch.maximum(std_t, policy._min_noise_std.flatten())
            if getattr(policy, "_clamp_std_max", False) and hasattr(
                policy, "_max_noise_std"
            ):
                std_t = torch.minimum(std_t, policy._max_noise_std.flatten())
            for axis, i in waist_idx.items():
                writer.add_scalar(f"Waist/{axis}/std_param", float(std_t[i].item()), it)

        # --- Rollout μ_abs (authority buffer) ---
        env = self._isaac_env()
        mu = getattr(env, "_diag_mu_delta_a_active", None)
        if torch.is_tensor(mu) and mu.ndim == 2 and int(mu.shape[-1]) == len(names):
            mu = mu.detach().float()
            for axis, i in waist_idx.items():
                writer.add_scalar(
                    f"Waist/{axis}/mu_abs", float(mu[:, i].abs().mean().item()), it
                )
            waist_mu_abs = mu[:, all_waist_idx].abs().mean()
            writer.add_scalar("Waist/group/mu_abs", float(waist_mu_abs.item()), it)
            if leg_idx:
                legs_mu_abs = mu[:, leg_idx].abs().mean()
                writer.add_scalar("Waist/legs/mu_abs", float(legs_mu_abs.item()), it)
                writer.add_scalar(
                    "Waist/legs_vs_waist/mu_abs_ratio",
                    float((legs_mu_abs / waist_mu_abs.clamp_min(1.0e-8)).item()),
                    it,
                )

            # Tilt-conditioned μ: does roll/pitch rise with relative tip?
            store = getattr(env, "_r3a_reward_diagnostics", None) or {}
            tilt_pair = store.get("tilt/relative_tilt")
            if isinstance(tilt_pair, tuple) and len(tilt_pair) == 2:
                tilt, tilt_mask = tilt_pair
                if (
                    torch.is_tensor(tilt)
                    and tilt.shape[0] == mu.shape[0]
                    and torch.is_tensor(tilt_mask)
                ):
                    tilt = tilt.detach().float().reshape(-1)
                    valid = (
                        tilt_mask.detach().reshape(-1).to(device=tilt.device) > 0.5
                    ) & torch.isfinite(tilt)
                    high = valid & (tilt > 0.30)
                    low = valid & (tilt <= 0.15)
                    for label, mask in (("high_tilt", high), ("low_tilt", low)):
                        if not bool(mask.any()):
                            continue
                        for axis, i in waist_idx.items():
                            writer.add_scalar(
                                f"Waist/TiltCond/{label}/{axis}_mu_abs",
                                float(mu[mask, i].abs().mean().item()),
                                it,
                            )
                        writer.add_scalar(
                            f"Waist/TiltCond/{label}/relative_tilt_mean",
                            float(tilt[mask].mean().item()),
                            it,
                        )
                    if bool(high.any()) and bool(low.any()):
                        for axis, i in waist_idx.items():
                            hi = mu[high, i].abs().mean().clamp_min(1.0e-8)
                            lo = mu[low, i].abs().mean().clamp_min(1.0e-8)
                            writer.add_scalar(
                                f"Waist/TiltCond/high_over_low/{axis}_mu_abs",
                                float((hi / lo).item()),
                                it,
                            )

        # --- Tilt + tip termination mirrors ---
        store = getattr(env, "_r3a_reward_diagnostics", None) or {}
        for src, dst in (
            ("tilt/relative_tilt", "Waist/Tilt/relative_tilt_mean"),
            ("tilt/relative_tilt_p90", "Waist/Tilt/relative_tilt_p90"),
            ("tilt/relative_tilt_p99", "Waist/Tilt/relative_tilt_p99"),
            ("tilt/world_tilt_p90", "Waist/Tilt/world_tilt_p90"),
            ("tilt/world_tilt_p99", "Waist/Tilt/world_tilt_p99"),
        ):
            pair = store.get(src)
            if not (isinstance(pair, tuple) and len(pair) == 2):
                continue
            value, mask = pair
            if not (torch.is_tensor(value) and torch.is_tensor(mask)):
                continue
            value = value.detach().float()
            mask = (
                mask.detach().to(device=value.device, dtype=value.dtype).clamp(min=0.0)
            )
            finite = torch.isfinite(value) & torch.isfinite(mask)
            mask = torch.where(finite, mask, torch.zeros_like(mask))
            denom = mask.sum()
            if float(denom.item()) <= 1.0e-6:
                continue
            writer.add_scalar(dst, float((value * mask).sum().div(denom).item()), it)

        tm = getattr(env, "termination_manager", None)
        term_dones = getattr(tm, "_term_dones", None) if tm is not None else None
        if isinstance(term_dones, dict) and "bad_orientation" in term_dones:
            bo = term_dones["bad_orientation"]
            if torch.is_tensor(bo):
                writer.add_scalar(
                    "Waist/Term/bad_orientation",
                    float(bo.detach().float().mean().item()),
                    it,
                )

    def _log_compact_residual_authority(self, it: int) -> None:
        """Small, orthogonal TB set for residual authority and SONIC deviation.

        Do not form the old family x terrain x phase Cartesian product.  One
        scalar is emitted per requested axis so a long run stays dashboardable.
        """
        writer = getattr(self, "writer", None)
        if writer is None or self._residual_mode != "delta_a":
            return
        env = self._isaac_env()
        mu = getattr(env, "_diag_mu_delta_a_active", None)
        a_sonic = getattr(env, "_diag_a_sonic", None)
        a_teacher = getattr(env, "_diag_a_teacher", None)
        active_indices = getattr(env, "_diag_delta_a_active_indices", None)
        if not all(
            torch.is_tensor(x) for x in (mu, a_sonic, a_teacher, active_indices)
        ):
            return
        mu = mu.detach().float()
        a_sonic = a_sonic.detach().float()
        a_teacher = a_teacher.detach().float()
        active_indices = active_indices.detach().long().reshape(-1)
        if mu.ndim != 2 or int(mu.shape[-1]) != int(active_indices.numel()):
            return
        sampled = (a_teacher - a_sonic)[:, active_indices]
        names = list(getattr(self.alg.policy, "delta_a_active_joint_names", ()) or ())
        if len(names) != int(mu.shape[-1]):
            return

        def masked_mean(
            values: torch.Tensor, mask: torch.Tensor | None = None
        ) -> float | None:
            values = values.reshape(values.shape[0], -1).mean(dim=-1)
            finite = torch.isfinite(values)
            if mask is not None:
                mask = mask.to(device=values.device, dtype=torch.bool).reshape(-1)
                if int(mask.numel()) != int(values.numel()):
                    return None
                finite &= mask
            if not bool(finite.any()):
                return None
            return float(values[finite].mean().item())

        mu_abs_env = mu.abs().mean(dim=-1)
        sampled_abs_env = sampled.abs().mean(dim=-1)
        writer.add_scalar(
            "Authority/mu_delta_a_abs", float(mu_abs_env.mean().item()), it
        )
        writer.add_scalar(
            "Authority/sampled_delta_a_abs", float(sampled_abs_env.mean().item()), it
        )
        for group, token in (
            ("hip", "hip"),
            ("knee", "knee"),
            ("ankle", "ankle"),
            ("waist", "waist"),
        ):
            idx = [i for i, name in enumerate(names) if token in name]
            if not idx:
                continue
            writer.add_scalar(
                f"Authority/JointGroup/{group}/mu_abs",
                float(mu[:, idx].abs().mean().item()),
                it,
            )
            writer.add_scalar(
                f"Authority/JointGroup/{group}/sample_abs",
                float(sampled[:, idx].abs().mean().item()),
                it,
            )

        # Directly answer whether the final command rotates away from the frozen
        # SONIC command.  Angle is more interpretable than cosine near 1.
        denom = a_sonic.norm(dim=-1) * a_teacher.norm(dim=-1)
        valid_angle = denom > 1.0e-8
        if bool(valid_angle.any()):
            cosine = (a_sonic * a_teacher).sum(dim=-1) / denom.clamp_min(1.0e-8)
            angle = torch.acos(cosine.clamp(-1.0, 1.0))
            writer.add_scalar(
                "Authority/sonic_final_angle_rad",
                float(angle[valid_angle].mean().item()),
                it,
            )

        # Flight is read from the two sidecar event records (left offset 0,
        # right offset 12).  We log a phase marginal, not phase x terrain.
        actor_obs = getattr(self, "_last_actor_obs", None)
        event = actor_obs.get("contact_event") if isinstance(actor_obs, dict) else None
        if torch.is_tensor(event) and event.shape[0] == mu.shape[0]:
            flat = event.reshape(event.shape[0], -1)
            if flat.shape[-1] >= 13:
                flight = (flat[:, 0] > 0.5) | (flat[:, 12] > 0.5)
                for label, mask in (("flight", flight), ("stance", ~flight)):
                    value = masked_mean(mu.abs(), mask)
                    if value is not None:
                        writer.add_scalar(f"Authority/Phase/{label}/mu_abs", value, it)

        # Read the latched target state; thresholds leave a neutral band.
        state = getattr(env, "_foothold_actual_v4_target_state", None)
        need = getattr(state, "need", None)
        valid = getattr(state, "valid", None)
        if torch.is_tensor(need) and need.shape[0] == mu.shape[0]:
            if torch.is_tensor(valid) and tuple(valid.shape) == tuple(need.shape):
                weights = valid.float()
                need_env = (need.float() * weights).sum(dim=-1) / weights.sum(
                    dim=-1
                ).clamp_min(1.0)
                has_event = weights.sum(dim=-1) > 0
            else:
                need_env = need.float().mean(dim=-1)
                has_event = torch.ones_like(need_env, dtype=torch.bool)
            for label, mask in (
                ("low", has_event & (need_env <= 0.1)),
                ("high", has_event & (need_env >= 0.5)),
            ):
                value = masked_mean(mu.abs(), mask)
                if value is not None:
                    writer.add_scalar(f"Authority/Need/{label}/mu_abs", value, it)

        # Terrain marginal: one authority scalar per configured terrain class.
        terrain = getattr(getattr(env, "scene", None), "terrain", None)
        terrain_types = getattr(terrain, "terrain_types", None)
        origins = getattr(terrain, "terrain_origins", None)
        generator_cfg = getattr(
            getattr(terrain, "cfg", None), "terrain_generator", None
        )
        sub_terrains = getattr(generator_cfg, "sub_terrains", None)
        if torch.is_tensor(terrain_types) and origins is not None and sub_terrains:
            terrain_names = list(sub_terrains.keys())
            proportions = [
                float(sub_terrains[name].proportion) for name in terrain_names
            ]
            total = max(sum(proportions), 1.0e-12)
            edges, running = [], 0.0
            for proportion in proportions:
                running += proportion / total
                edges.append(running)
            num_cols = int(origins.shape[1])
            col_names = []
            for col in range(num_cols):
                fraction = col / num_cols + 0.001
                index = next(
                    (i for i, edge in enumerate(edges) if fraction < edge),
                    len(edges) - 1,
                )
                col_names.append(terrain_names[index])
            for terrain_name in terrain_names:
                columns = [
                    i for i, name in enumerate(col_names) if name == terrain_name
                ]
                mask = torch.zeros_like(terrain_types, dtype=torch.bool)
                for col in columns:
                    mask |= terrain_types == col
                value = masked_mean(mu.abs(), mask)
                if value is not None:
                    writer.add_scalar(
                        f"Authority/Terrain/{terrain_name}/mu_abs", value, it
                    )

        # Motion-family marginal.  Convert active local ids back to catalog ids,
        # then use the sampler pools that produced the fixed 2048-motion batch.
        try:
            cmd = env.command_manager.get_term("motion")
            sampler = getattr(cmd, "motion_family_sampler", None)
            motion_ids = getattr(cmd, "motion_ids", None)
            if sampler is not None and torch.is_tensor(motion_ids):
                dataset_ids = cmd.motion_lib.get_motion_ids_in_dataset(motion_ids).to(
                    device=mu.device, dtype=torch.long
                )
                for family, pool in sampler.pools.items():
                    pool = pool.to(device=mu.device, dtype=torch.long)
                    value = masked_mean(mu.abs(), torch.isin(dataset_ids, pool))
                    if value is not None:
                        writer.add_scalar(
                            f"Authority/MotionFamily/{family}/mu_abs", value, it
                        )
        except (AttributeError, KeyError, RuntimeError, ValueError):
            # Diagnostics must never perturb the rollout.
            pass

    def _log_event_gru_init(self) -> None:
        policy = self.alg.policy
        adaptor = getattr(getattr(policy, "actor_module", None), "adaptor", None)
        enabled = bool(getattr(adaptor, "enable_event_gru", False))
        event_dim = int(self._perceptive_obs_cfg.get("contact_event_dim", 0))
        gru_hidden = int(getattr(adaptor, "gru_hidden", 0) or 0)
        wz_zero = True
        event_mod = getattr(adaptor, "event_mod", None)
        if event_mod is not None and getattr(event_mod, "weight", None) is not None:
            wz_zero = bool(
                torch.equal(event_mod.weight, torch.zeros_like(event_mod.weight))
            )
        print(
            f"[INFO] V7 Event-GRU: is_recurrent={bool(getattr(policy, 'is_recurrent', False))} "
            f"enable_event_gru={enabled} contact_event_dim={event_dim} "
            f"gru_hidden={gru_hidden} W_z_zero={wz_zero} "
            f"a_sonic_bypass_attn={bool(getattr(adaptor, 'a_sonic_bypass_attn', False))}"
        )

    def _log_event_gru_diagnostics(self, it: int) -> None:
        """TB + stdout: contact_event sidecar and live GRU hidden (cross-rollout)."""
        policy = self.alg.policy
        adaptor = getattr(getattr(policy, "actor_module", None), "adaptor", None)
        if not bool(getattr(adaptor, "enable_event_gru", False)):
            return
        writer = getattr(self, "writer", None)
        event = None
        last = getattr(self, "_last_actor_obs", None)
        if isinstance(last, dict):
            event = last.get("contact_event")
        hidden = None
        getter = getattr(policy, "get_hidden_states", None)
        if callable(getter):
            hidden_a, _ = getter()
            hidden = hidden_a

        def _scalar(name: str, value: float) -> None:
            if writer is not None and hasattr(writer, "add_scalar"):
                writer.add_scalar(name, float(value), it)

        event_dim = 0.0
        flight_ref = u_mean = t_remain = 0.0
        liftoff = touchdown = 0.0
        if torch.is_tensor(event) and event.numel() > 0:
            flat = event.reshape(event.shape[0], -1)
            event_dim = float(flat.shape[-1])
            if flat.shape[-1] >= 28:
                flight = torch.stack((flat[:, 0], flat[:, 12]), dim=-1)
                u = torch.stack((flat[:, 1], flat[:, 13]), dim=-1)
                remain = torch.stack((flat[:, 2], flat[:, 14]), dim=-1)
                flight_ref = float(flight.mean().item())
                active = flight > 0.5
                if bool(active.any()):
                    u_mean = float(u[active].mean().item())
                    t_remain = float(remain[active].mean().item())
                liftoff = float(
                    torch.stack((flat[:, 10], flat[:, 22]), dim=-1).mean().item()
                )
                touchdown = float(
                    torch.stack((flat[:, 11], flat[:, 23]), dim=-1).mean().item()
                )

        hidden_l2 = 0.0
        alive = 0.0
        if torch.is_tensor(hidden):
            # GRU hidden: (num_layers, N, H)
            env_norm = (
                hidden.detach().float().reshape(hidden.shape[0], hidden.shape[1], -1)
            )
            env_l2 = env_norm.norm(dim=-1).mean(dim=0)
            hidden_l2 = float(env_l2.mean().item())
            alive = float((env_l2 > 1.0e-8).float().mean().item())

        _scalar("EventGru/flight_ref_rate", flight_ref)
        _scalar("EventGru/u_mean_active", u_mean)
        _scalar("EventGru/t_remain_mean_active", t_remain)
        _scalar("EventGru/liftoff_edge_rate", liftoff)
        _scalar("EventGru/touchdown_edge_rate", touchdown)
        _scalar("EventGru/hidden_l2", hidden_l2)
        print(
            f"[EventGru] it={it} dim={event_dim:.0f} flight_ref={flight_ref:.3f} "
            f"u={u_mean:.3f} T_remain={t_remain:.3f} lo={liftoff:.4f} td={touchdown:.4f} "
            f"hidden_l2={hidden_l2:.4f} alive={alive:.3f}",
            flush=True,
        )

    def _log_r3a_reward_diagnostics(self, it: int) -> None:
        """Log a compact Event allowlist plus Reward geometry (global + terrain).

        Reward functions publish ``(value, mask)`` tensors for the latest sim
        step. Event/* used to be expanded across family × topology × terrain
        (thousands of TB series); long runs only keep the foothold/clock
        allowlist at global scope.
        """
        if getattr(self, "writer", None) is None:
            return
        base = self._isaac_env()
        diagnostics = getattr(base, "_r3a_reward_diagnostics", None)
        if not diagnostics:
            return

        def align_env_group_mask(
            mask: torch.Tensor, env_mask: torch.Tensor
        ) -> torch.Tensor | None:
            """Skip Family/Terrain reduce when diagnostic N != num_envs."""
            if mask.shape[0] != env_mask.shape[0]:
                return None
            return mask * env_mask.to(device=mask.device, dtype=mask.dtype).view(
                (-1,) + (1,) * (mask.ndim - 1)
            )

        def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> float | None:
            value = value.float()
            mask = mask.to(device=value.device, dtype=value.dtype).clamp(min=0.0)
            finite = torch.isfinite(value) & torch.isfinite(mask)
            mask = torch.where(finite, mask, torch.zeros_like(mask))
            value = torch.where(finite, value, torch.zeros_like(value))
            denom = mask.sum()
            if float(denom.item()) <= 1.0e-6:
                return None
            return float((value * mask).sum().div(denom).item())

        for name, (value, mask) in diagnostics.items():
            is_event = name.startswith("event/")
            metric = name.removeprefix("event/")
            if is_event and (
                metric.startswith("auth/") or metric not in _EVENT_TB_KEEP
            ):
                continue
            mean = masked_mean(value, mask)
            if mean is not None:
                prefix = "Event" if is_event else "Reward"
                self.writer.add_scalar(f"{prefix}/{metric}", mean, it)

        terrain = getattr(getattr(base, "scene", None), "terrain", None)
        terrain_types = getattr(terrain, "terrain_types", None)
        origins = getattr(terrain, "terrain_origins", None)
        generator_cfg = getattr(
            getattr(terrain, "cfg", None), "terrain_generator", None
        )
        sub_terrains = getattr(generator_cfg, "sub_terrains", None)
        if terrain_types is None or origins is None or not sub_terrains:
            return

        num_cols = int(origins.shape[1])
        names = list(sub_terrains.keys())
        proportions = [float(sub_terrains[name].proportion) for name in names]
        total = max(sum(proportions), 1.0e-12)
        cumulative, running = [], 0.0
        for proportion in proportions:
            running += proportion / total
            cumulative.append(running)
        column_names: list[str] = []
        for col in range(num_cols):
            fraction = col / num_cols + 0.001
            index = next(
                (i for i, edge in enumerate(cumulative) if fraction < edge),
                len(names) - 1,
            )
            column_names.append(names[index])

        for terrain_name in names:
            columns = [i for i, name in enumerate(column_names) if name == terrain_name]
            if not columns:
                continue
            env_mask = torch.zeros_like(terrain_types, dtype=torch.bool)
            for col in columns:
                env_mask |= terrain_types == col
            for metric_name, (value, mask) in diagnostics.items():
                if metric_name.startswith("event/"):
                    continue
                group_mask = align_env_group_mask(mask, env_mask)
                if group_mask is None:
                    continue
                mean = masked_mean(value, group_mask)
                if mean is not None:
                    self.writer.add_scalar(
                        f"Reward/Terrain/{terrain_name}/{metric_name}", mean, it
                    )

    def _log_action_std_groups(self, it: int) -> None:
        """Per-group residual std for early detection of wrist-roll collapse."""
        if getattr(self, "writer", None) is None:
            return
        policy = self.alg.policy
        if getattr(policy, "noise_std_type", "scalar") == "scalar" and hasattr(
            policy, "std"
        ):
            std = policy.std.detach()
        elif getattr(policy, "noise_std_type", None) == "log" and hasattr(
            policy, "log_std"
        ):
            std = policy.log_std.detach().exp()
        else:
            return

        # Log the effective PPO-dim distribution std, not ``action_std`` expanded
        # across the latest minibatch.  The raw parameter can briefly cross a
        # bound after the final optimizer step, before the next distribution
        # update clamps it, so mirror those bounds here as well.
        if hasattr(policy, "_min_noise_std"):
            std = torch.maximum(std, policy._min_noise_std)
        if getattr(policy, "_clamp_std_max", False) and hasattr(
            policy, "_max_noise_std"
        ):
            std = torch.minimum(std, policy._max_noise_std)
        std = std.flatten()
        self.writer.add_scalar("std/min", float(std.min().item()), it)

        names = list(getattr(policy, "delta_a_active_joint_names", ()) or ())
        if len(names) != int(std.numel()):
            # Δh / unknown layout — only global min is meaningful.
            return

        legs = [std[i] for i, n in enumerate(names) if is_leg_joint(n)]
        waist = [std[i] for i, n in enumerate(names) if is_waist_joint(n)]
        arms = [
            std[i] for i, n in enumerate(names) if is_arm_joint(n) and "wrist" not in n
        ]
        wrists = [std[i] for i, n in enumerate(names) if "wrist" in n]
        if legs:
            self.writer.add_scalar(
                "std/legs_mean", float(torch.stack(legs).mean().item()), it
            )
        if waist:
            self.writer.add_scalar(
                "std/waist_mean", float(torch.stack(waist).mean().item()), it
            )
        if arms:
            self.writer.add_scalar(
                "std/arms_mean", float(torch.stack(arms).mean().item()), it
            )
        if wrists:
            self.writer.add_scalar(
                "std/wrist_mean", float(torch.stack(wrists).mean().item()), it
            )
        for target in ("left_wrist_roll_joint", "right_wrist_roll_joint"):
            if target in names:
                self.writer.add_scalar(
                    f"std/{target.replace('_joint', '')}",
                    float(std[names.index(target)].item()),
                    it,
                )
        for i, name in enumerate(names):
            self.writer.add_scalar(f"std/joint/{name}", float(std[i].item()), it)

    def _log_authority_static_table(self, it: int) -> None:
        """Once-per-run ``Authority/scale/*`` and ``Authority/mag_weight/*``."""
        if getattr(self, "_authority_static_logged", False):
            return
        if getattr(self, "writer", None) is None:
            return
        try:
            env = self._isaac_env()
            term = env.action_manager.get_term("JointPositionAction")
        except (AttributeError, KeyError):
            return
        names = [str(n) for n in (getattr(term, "_joint_names", ()) or ())]
        scale = getattr(term, "_scale", None)
        if not names or not torch.is_tensor(scale):
            return
        scale_t = cast(torch.Tensor, scale)
        scale_j = scale_t[0] if scale_t.ndim == 2 else scale_t
        if int(scale_j.numel()) != len(names):
            return
        policy_names = [
            str(n)
            for n in (getattr(self.alg.policy, "delta_a_active_joint_names", ()) or ())
        ]
        active_name_set = set(policy_names)
        for i, name in enumerate(names):
            if active_name_set and name not in active_name_set:
                continue
            self.writer.add_scalar(
                f"Authority/scale/{name}", float(scale_j[i].item()), it
            )
        mag = self._resolve_residual_magnitude_dim_weights(policy_names)
        for name, weight in zip(policy_names, mag):
            self.writer.add_scalar(f"Authority/mag_weight/{name}", float(weight), it)
        self._authority_static_logged = True

    def _resolve_residual_magnitude_dim_weights(
        self, policy_names: list[str]
    ) -> list[float]:
        raw = None
        cfg = getattr(self, "cfg", None)
        if isinstance(cfg, dict):
            raw = cfg.get("residual_magnitude_dim_weights")
            if raw is None and isinstance(cfg.get("algorithm"), dict):
                raw = cfg["algorithm"].get("residual_magnitude_dim_weights")
        if raw is not None:
            weights = [float(x) for x in raw]
            if len(weights) == len(policy_names):
                return weights
        return [0.25 if is_leg_joint(name) else 1.0 for name in policy_names]

    def get_inference_policy(self, device=None):
        """Return a callable that outputs **joint** actions for ``env.step``."""
        self.eval_mode()
        if device is not None:
            self.alg.policy.to(device)
            if self.cfg["empirical_normalization"]:
                self.obs_normalizer.to(device)

        def _policy(obs):
            x = self.obs_normalizer(obs) if self.cfg["empirical_normalization"] else obs
            policy = self.alg.policy
            if getattr(policy, "is_recurrent", False):
                env = self._isaac_env()
                length = getattr(env, "episode_length_buf", None)
                if torch.is_tensor(length):
                    policy.reset((length <= 0).to(dtype=length.dtype))
            return policy.act_inference_env(x)

        return _policy

    def _motion_adaptive_sampling_state(self):
        base = self._isaac_env()
        if not hasattr(base, "command_manager"):
            return None
        try:
            cmd = base.command_manager.get_term("motion")
        except Exception:  # noqa: BLE001
            return None
        motion_lib = getattr(cmd, "motion_lib", None)
        get_state = getattr(motion_lib, "get_state_dict", None)
        if not callable(get_state):
            return None
        state = get_state()
        return {
            key: value.detach().cpu().clone() if torch.is_tensor(value) else value
            for key, value in state.items()
        }

    def _restore_motion_adaptive_sampling_state(self, state) -> None:
        if not state:
            return
        base = self._isaac_env()
        if not hasattr(base, "command_manager"):
            return
        try:
            cmd = base.command_manager.get_term("motion")
        except Exception:  # noqa: BLE001
            return
        motion_lib = getattr(cmd, "motion_lib", None)
        load_state = getattr(motion_lib, "load_state_dict", None)
        if callable(load_state):
            load_state(state)
        refresh = getattr(cmd, "refresh_family_active_sampling_probabilities", None)
        if callable(refresh):
            refresh()

    def _event_curr_curriculum_state(self) -> dict:
        """Snapshot EventCurr competence / rollout / terrain levels for resume."""
        base = self._isaac_env()
        terrain = getattr(getattr(base, "scene", None), "terrain", None)
        if terrain is None:
            return {}
        out: dict = {}
        for attr in (
            "_r3a_competence_level",
            "_r3a_rollout_mode",
            "_adapt_lead_curr_success_streak",
            "_adapt_lead_curr_fail_streak",
        ):
            val = getattr(base, attr, None)
            if torch.is_tensor(val):
                out[attr] = val.detach().cpu().clone()
        for key in ("terrain_levels", "terrain_types"):
            val = getattr(terrain, key, None)
            if torch.is_tensor(val):
                out[key] = val.detach().cpu().clone()
        return out

    def _apply_event_curr_levels_(
        self, levels: torch.Tensor, *, also_set_terrain: bool = True
    ) -> None:
        """Write competence (+ optional terrain) and refresh env origins."""
        base = self._isaac_env()
        terrain = getattr(getattr(base, "scene", None), "terrain", None)
        if terrain is None or not torch.is_tensor(
            getattr(terrain, "terrain_levels", None)
        ):
            return
        n = int(base.num_envs)
        device = base.device
        max_row = max(
            int(getattr(terrain, "max_terrain_level", terrain.terrain_origins.shape[0]))
            - 1,
            0,
        )
        levels = (
            levels.to(device=device, dtype=torch.long).reshape(-1).clamp(0, max_row)
        )
        if levels.numel() != n:
            raise ValueError(
                f"EventCurr level restore size mismatch: got {levels.numel()}, need {n}"
            )
        base._r3a_competence_level = levels.clone()
        if not (
            hasattr(base, "_r3a_rollout_mode")
            and torch.is_tensor(base._r3a_rollout_mode)
            and base._r3a_rollout_mode.numel() == n
        ):
            base._r3a_rollout_mode = torch.zeros(n, device=device, dtype=torch.long)
        if not (
            hasattr(base, "_adapt_lead_curr_success_streak")
            and torch.is_tensor(base._adapt_lead_curr_success_streak)
            and base._adapt_lead_curr_success_streak.numel() == n
        ):
            base._adapt_lead_curr_success_streak = torch.zeros(
                n, device=device, dtype=torch.long
            )
            base._adapt_lead_curr_fail_streak = torch.zeros(
                n, device=device, dtype=torch.long
            )
        if also_set_terrain:
            terrain.terrain_levels[:] = levels
            terrain.env_origins[:] = terrain.terrain_origins[
                terrain.terrain_levels, terrain.terrain_types
            ]

    def _seed_event_curr_competence_from_mean(self, mean: float) -> None:
        """Approximate restore when ckpt lacks per-env EventCurr state.

        Uses a two-level mixture so ``E[level] ≈ mean`` (e.g. 0.26 → ~26% L1).
        """
        base = self._isaac_env()
        terrain = getattr(getattr(base, "scene", None), "terrain", None)
        if terrain is None:
            return
        n = int(base.num_envs)
        device = base.device
        max_row = max(
            int(getattr(terrain, "max_terrain_level", terrain.terrain_origins.shape[0]))
            - 1,
            0,
        )
        mean = float(max(0.0, min(float(mean), float(max_row))))
        lo = int(math.floor(mean))
        hi = min(lo + 1, max_row)
        frac = mean - float(lo)
        levels = torch.full((n,), lo, device=device, dtype=torch.long)
        n_hi = int(round(frac * n))
        if n_hi > 0:
            idx = torch.randperm(n, device=device)[:n_hi]
            levels[idx] = hi
        self._apply_event_curr_levels_(levels, also_set_terrain=True)
        print(
            "[INFO] EventCurr competence seeded from mean="
            f"{mean:.4f} → realised_mean={levels.float().mean().item():.4f} "
            f"(L{lo}/{hi} mix); streaks reset."
        )

    def _restore_event_curr_curriculum_state(self, state) -> None:
        """Restore saved terrain state and optional EventCurr buffers from checkpoint.

        ``terrain_levels`` is meaningful for every terrain curriculum, including
        the horizon-only PosTrack curriculum which deliberately has no
        ``_r3a_competence_level`` buffer.  Do not make restoring it contingent
        on EventCurr-specific state.
        """
        base = self._isaac_env()
        terrain = getattr(getattr(base, "scene", None), "terrain", None)
        if terrain is None:
            return
        n = int(base.num_envs)
        device = base.device
        restored = False
        if state:
            terr_lv = state.get("terrain_levels")
            if torch.is_tensor(terr_lv) and int(terr_lv.numel()) == n:
                origins = terrain.terrain_origins
                max_row = max(int(origins.shape[0]) - 1, 0)
                max_col = max(int(origins.shape[1]) - 1, 0)
                levels = terr_lv.to(
                    device=device, dtype=terrain.terrain_levels.dtype
                ).clamp(0, max_row)
                terrain.terrain_levels[:] = levels
                terr_ty = state.get("terrain_types")
                if torch.is_tensor(terr_ty) and int(terr_ty.numel()) == n:
                    ckpt_lmax = int(terr_lv.max().item())
                    ckpt_tmax = int(terr_ty.max().item())
                    if ckpt_lmax > max_row or ckpt_tmax > max_col:
                        print(
                            "[WARN] Terrain curriculum clamped to live mesh "
                            f"{max_row + 1}x{max_col + 1} "
                            f"(ckpt level_max={ckpt_lmax} type_max={ckpt_tmax}); "
                            "eval/schedule will re-pin origins."
                        )
                    terrain.terrain_types[:] = terr_ty.to(
                        device=device, dtype=terrain.terrain_types.dtype
                    ).clamp(0, max_col)
                else:
                    terrain.terrain_types.clamp_(0, max_col)
                terrain.env_origins[:] = terrain.terrain_origins[
                    terrain.terrain_levels, terrain.terrain_types
                ]
                restored = True
                print(
                    "[INFO] Terrain curriculum restored from checkpoint: "
                    f"level_mean={terrain.terrain_levels.float().mean().item():.4f}"
                )

            comp = state.get("_r3a_competence_level")
            if torch.is_tensor(comp) and int(comp.numel()) == n:
                for attr in (
                    "_r3a_competence_level",
                    "_r3a_rollout_mode",
                    "_adapt_lead_curr_success_streak",
                    "_adapt_lead_curr_fail_streak",
                ):
                    src = state.get(attr)
                    if torch.is_tensor(src) and int(src.numel()) == n:
                        setattr(
                            base,
                            attr,
                            src.to(device=device, dtype=torch.long).clone(),
                        )
                if not restored:
                    terrain.terrain_levels[:] = base._r3a_competence_level.to(
                        dtype=terrain.terrain_levels.dtype
                    )
                restored = True
                print(
                    "[INFO] EventCurr curriculum restored from checkpoint: "
                    f"competence_mean={base._r3a_competence_level.float().mean().item():.4f}"
                )
        if restored:
            return
        mean = self.cfg.get("resume_event_curr_competence_mean", None)
        if mean is None:
            return
        mean_f = float(mean)
        # RunnerCfg uses ``-1.0`` as the disabled sentinel (Optional floats break
        # IsaacLab configclass typing when default is None).
        if mean_f < 0.0:
            return
        self._seed_event_curr_competence_from_mean(mean_f)

    def _hard_pair_enabled(self) -> bool:
        """True only when the live motion command enables hard-pair sampling."""
        try:
            cmd = self._isaac_env().command_manager.get_term("motion")
            cfg = getattr(getattr(cmd, "cfg", None), "hard_pair_sampling", None)
            if isinstance(cfg, dict):
                return bool(cfg.get("enabled", False))
        except Exception:  # noqa: BLE001
            return False
        return False

    def _hard_pair_curriculum_state(self) -> dict | None:
        """Snapshot long-term hard-pair buffer + base competence for resume.

        No-op for ordinary PosTrack / Teacher tasks (``hard_pair_sampling`` off).
        """
        if not self._hard_pair_enabled():
            return None
        base = self._isaac_env()
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.curriculums import (
            hard_pair_curriculum_state_dict,
        )

        try:
            return hard_pair_curriculum_state_dict(base)
        except Exception:  # noqa: BLE001
            return None

    def _restore_hard_pair_curriculum_state(self, state) -> None:
        if not state or not self._hard_pair_enabled():
            return
        base = self._isaac_env()
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.curriculums import (
            restore_hard_pair_curriculum_state,
        )

        restore_hard_pair_curriculum_state(base, state)
        # Fresh env + restored long-term state is not a coherent episode. Force a
        # full reset so 70/30 sampling re-latches identity under restored competence.
        self._resync_env_after_hard_pair_resume(state)

    def _resync_env_after_hard_pair_resume(self, long_term_state) -> None:
        """``env.reset()`` + Event-GRU clear after hard-pair long-term restore.

        Isaac ``_reset_idx`` runs curriculum.compute *before* command resample.
        We skip that scoring pass, then re-apply long-term state without rewriting
        the terrain origins that the fresh 70/30 latch just chose.
        """
        if not self._hard_pair_enabled():
            return
        base = self._isaac_env()
        from unitree_rl_lab.tasks.perceptive_sonic.mdp.curriculums import (
            clear_hard_pair_episode_identity,
            restore_hard_pair_curriculum_state,
        )

        clear_hard_pair_episode_identity(base)
        base._hard_pair_skip_curriculum_scoring = True

        command_manager = getattr(base, "command_manager", None)
        terms = getattr(command_manager, "_terms", None) or {}
        for term in terms.values():
            self._materialize_inference_attrs(term)
            metrics = getattr(term, "metrics", None)
            if isinstance(metrics, dict):
                for key, val in list(metrics.items()):
                    if torch.is_tensor(val):
                        metrics[key] = val.clone()
        self._materialize_env_for_reset(base)

        with torch.no_grad():
            real = (
                self.env._env if isinstance(self.env, _DeltaHToJointEnv) else self.env
            )
            real.reset()

        # Preserve reset-latched episode identity / hard terrain; only heal
        # long-term tensors if the skipped curriculum path was bypassed.
        restore_hard_pair_curriculum_state(
            base, long_term_state, apply_competence_to_terrain=False
        )
        self._reset_event_gru_after_admin_reset()
        print(
            "[INFO] Hard-pair resume: full env.reset() + Event-GRU clear "
            "(long-term buffer/competence only; episode identity re-latched)."
        )

    def save(self, path: str, infos=None):
        super().save(path, infos=infos)
        state = self._motion_adaptive_sampling_state()
        event_curr_state = self._event_curr_curriculum_state()
        hard_pair_state = self._hard_pair_curriculum_state()
        get_optimization_state = getattr(
            self.alg, "optimization_diagnostics_state_dict", None
        )
        optimization_state = (
            get_optimization_state() if callable(get_optimization_state) else None
        )
        if state or event_curr_state or hard_pair_state or optimization_state:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if state:
                checkpoint["motion_adaptive_sampling_state"] = state
            if event_curr_state:
                checkpoint["event_curr_curriculum_state"] = event_curr_state
            if hard_pair_state:
                checkpoint["hard_pair_curriculum_state"] = hard_pair_state
            if optimization_state:
                checkpoint["optimization_diagnostics_state"] = optimization_state
            torch.save(checkpoint, path)

    def load(self, path: str, load_optimizer: bool = True):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        try:
            infos = super().load(path, load_optimizer=load_optimizer)
        except (ValueError, RuntimeError) as exc:
            print(
                f"[WARN] Optimizer load failed ({exc}); reloading weights without optimizer state."
            )
            infos = super().load(path, load_optimizer=False)
        self._restore_motion_adaptive_sampling_state(
            checkpoint.get("motion_adaptive_sampling_state")
        )
        self._restore_event_curr_curriculum_state(
            checkpoint.get("event_curr_curriculum_state")
        )
        self._restore_hard_pair_curriculum_state(
            checkpoint.get("hard_pair_curriculum_state")
        )
        restore_optimization_state = getattr(
            self.alg, "load_optimization_diagnostics_state_dict", None
        )
        # Fresh optimizer → also drop sticky LR-floor history so adaptive LR
        # can re-settle under the new reward / schedule.
        if load_optimizer and callable(restore_optimization_state):
            restore_optimization_state(checkpoint.get("optimization_diagnostics_state"))
        elif callable(restore_optimization_state):
            restore_optimization_state(None)
            print("[INFO] Skipped optimizer + LR-floor diagnostic restore on resume.")
        self._reapply_optimizer_and_noise_overrides()
        return infos

    def _reapply_optimizer_and_noise_overrides(self) -> None:
        actor_lr = float(self.alg_cfg.get("learning_rate", 3.0e-4))
        critic_lr = float(self.alg_cfg.get("critic_learning_rate", 1.0e-3))
        preserve_actor_lr = bool(self.cfg.get("resume_preserve_actor_lr", False))
        if hasattr(self.alg, "_set_actor_learning_rate"):
            if preserve_actor_lr:
                restored_actor_lr = next(
                    (
                        float(group["lr"])
                        for group in self.alg.optimizer.param_groups
                        if group.get("name", "actor") == "actor"
                    ),
                    actor_lr,
                )
                self.alg.learning_rate = restored_actor_lr
            else:
                self.alg._set_actor_learning_rate(actor_lr)
            self.alg._set_critic_learning_rate(critic_lr)
            self.alg.adaptive_lr_min = float(
                self.alg_cfg.get("adaptive_lr_min", 1.0e-5)
            )
            self.alg.adaptive_lr_max = float(
                self.alg_cfg.get("adaptive_lr_max", 1.0e-3)
            )
        else:
            self.alg.learning_rate = actor_lr
            for param_group in self.alg.optimizer.param_groups:
                param_group["lr"] = actor_lr
        print(
            f"[INFO] Teacher LR {'preserved' if preserve_actor_lr else 'forced'} "
            f"actor={self.alg.learning_rate} critic={critic_lr} "
            f"(schedule={self.alg_cfg.get('schedule', '?')}, "
            f"action=Δh/{self._policy_action_dim})"
        )

        policy = self.alg.policy
        max_std_cfg = self.policy_cfg.get(
            "max_noise_std", getattr(policy, "max_noise_std", 0.5)
        )
        do_reset = bool(self.policy_cfg.get("resume_std_reset", False))
        reset_thr = float(self.policy_cfg.get("resume_std_reset_threshold", 0.14))
        reset_std_cfg = self.policy_cfg.get("resume_noise_std", 0.08)
        min_std_cfg = self.policy_cfg.get("min_noise_std", 1.0e-3)
        if hasattr(policy, "max_noise_std"):
            policy.max_noise_std = max_std_cfg

        if getattr(policy, "noise_std_type", "scalar") == "scalar" and hasattr(
            policy, "std"
        ):
            with torch.no_grad():
                cur = float(policy.std.detach().mean().item())
                min_std = _cfg_std_to_tensor(
                    min_std_cfg, policy.std, name="min_noise_std"
                )
                max_std = _cfg_std_to_tensor(
                    max_std_cfg, policy.std, name="max_noise_std"
                )
                if hasattr(policy, "_min_noise_std"):
                    policy._min_noise_std.copy_(min_std)
                if hasattr(policy, "_max_noise_std") and _cfg_std_cap_active(
                    max_std_cfg
                ):
                    policy._max_noise_std.copy_(max_std)
                if do_reset and cur >= reset_thr:
                    reset_std = _cfg_std_to_tensor(
                        reset_std_cfg, policy.std, name="resume_noise_std"
                    )
                    policy.std.copy_(reset_std)
                    print(
                        f"[INFO] Teacher residual std reset mean {cur:.4f} → {reset_std_cfg} (cap={max_std_cfg})"
                    )
                else:
                    if _cfg_std_cap_active(max_std_cfg):
                        policy.std.clamp_(min_std, max_std)
                    else:
                        policy.std.clamp_(min=min_std)
                    print(
                        f"[INFO] Teacher residual std inherited from ckpt "
                        f"mean={float(policy.std.mean()):.4f} "
                        f"(cap={'none' if not _cfg_std_cap_active(max_std_cfg) else max_std_cfg}, reset={do_reset})"
                    )
        elif getattr(policy, "noise_std_type", None) == "log" and hasattr(
            policy, "log_std"
        ):
            with torch.no_grad():
                cur = float(torch.exp(policy.log_std.detach()).mean().item())
                min_std = _cfg_std_to_tensor(
                    min_std_cfg, policy.log_std, name="min_noise_std"
                )
                max_std = _cfg_std_to_tensor(
                    max_std_cfg, policy.log_std, name="max_noise_std"
                )
                if do_reset and cur >= reset_thr:
                    reset_std = _cfg_std_to_tensor(
                        reset_std_cfg, policy.log_std, name="resume_noise_std"
                    )
                    policy.log_std.copy_(torch.log(reset_std.clamp(min=1.0e-8)))
                    print(
                        f"[INFO] Teacher residual log_std reset from std_mean={cur:.4f} → {reset_std_cfg}"
                    )
                else:
                    if _cfg_std_cap_active(max_std_cfg):
                        policy.log_std.clamp_(
                            torch.log(min_std.clamp(min=1.0e-8)),
                            torch.log(max_std.clamp(min=1.0e-8)),
                        )
                    else:
                        policy.log_std.clamp_(min=torch.log(min_std.clamp(min=1.0e-8)))
                    print(
                        f"[INFO] Teacher residual log_std inherited from ckpt "
                        f"std_mean={float(torch.exp(policy.log_std).mean()):.4f} "
                        f"(cap={'none' if not _cfg_std_cap_active(max_std_cfg) else max_std_cfg}, reset={do_reset})"
                    )

    def load_frozen_sonic_checkpoint(self, path: str):
        path = os.path.expanduser(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"SONIC checkpoint not found: {path}")
        print(f"[INFO] Loading frozen SONIC checkpoint: {path}")

        os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
        try:
            import sys

            import trl.trainer.utils
            from trl.experimental.ppo.ppo_trainer import OnlineTrainerState, exact_div

            trl.trainer.utils.OnlineTrainerState = OnlineTrainerState
            trl.trainer.utils.exact_div = exact_div
            sys.modules["trl.trainer.utils"].OnlineTrainerState = OnlineTrainerState
            sys.modules["trl.trainer.utils"].exact_div = exact_div
        except ImportError:
            pass

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
            checkpoint = checkpoint["policy_state_dict"]
        self.alg.policy.load_state_dict(checkpoint, strict=False)
        policy = self.alg.policy
        init_std_cfg = self.policy_cfg.get("init_noise_std", 0.05)
        train_std = bool(self.policy_cfg.get("train_action_std", True))
        max_std_cfg = self.policy_cfg.get("max_noise_std", 0.5)
        min_std_cfg = self.policy_cfg.get("min_noise_std", 1.0e-3)
        if hasattr(policy, "max_noise_std"):
            policy.max_noise_std = max_std_cfg
        if getattr(policy, "noise_std_type", "scalar") == "scalar" and hasattr(
            policy, "std"
        ):
            with torch.no_grad():
                init_std = _cfg_std_to_tensor(
                    init_std_cfg, policy.std, name="init_noise_std"
                )
                min_std = _cfg_std_to_tensor(
                    min_std_cfg, policy.std, name="min_noise_std"
                )
                max_std = _cfg_std_to_tensor(
                    max_std_cfg, policy.std, name="max_noise_std"
                )
                if hasattr(policy, "_min_noise_std"):
                    policy._min_noise_std.copy_(min_std)
                if hasattr(policy, "_max_noise_std") and _cfg_std_cap_active(
                    max_std_cfg
                ):
                    policy._max_noise_std.copy_(max_std)
                policy.std.copy_(init_std)
            print(
                f"[INFO] Teacher residual noise std init={init_std_cfg} "
                f"(learnable={train_std}; "
                f"cap={'none' if not _cfg_std_cap_active(max_std_cfg) else max_std_cfg}; "
                f"dim={self._policy_action_dim})"
            )
        elif getattr(policy, "noise_std_type", None) == "log" and hasattr(
            policy, "log_std"
        ):
            with torch.no_grad():
                init_std = _cfg_std_to_tensor(
                    init_std_cfg, policy.log_std, name="init_noise_std"
                )
                policy.log_std.copy_(torch.log(init_std.clamp(min=1.0e-8)))
            print(
                f"[INFO] Teacher residual log_std init=log({init_std_cfg}) "
                f"(learnable={train_std}; "
                f"cap={'none' if not _cfg_std_cap_active(max_std_cfg) else max_std_cfg}; "
                f"dim={self._policy_action_dim})"
            )

    def _resolve_actor_obs_dim(self, obs, extras) -> int:
        return perceptive_obs_flat_dim(self._perceptive_obs_cfg)

    def _prepare_rollout_obs(self, obs, infos) -> torch.Tensor:
        if infos is not None:
            infos.setdefault("observations", {})
            infos["observations"].setdefault("policy", obs)
        actor_obs = assemble_perceptive_obs_dict(obs, infos, self._perceptive_obs_cfg)
        self._last_actor_obs = actor_obs
        self._last_rollout_infos = infos

        height_center = int(self._perceptive_obs_cfg.get("height_map_center_index", 0))
        flat_mask = compute_flat_mask(
            actor_obs["height_map"],
            variance_threshold=self._flat_height_var_threshold,
            center_index=height_center,
            gate_mode=self._flat_identity_gate_mode,
            flat_dh=self._flat_local_flat_dh,
            hard_dh=self._flat_local_hard_dh,
            crop_x_back=self._flat_local_crop_x_back,
            crop_x_front=self._flat_local_crop_x_front,
            crop_y_half_width=self._flat_local_crop_y_half_width,
        )

        self._flat_mask_for_transition = self._pending_flat_mask
        self._pending_flat_mask = flat_mask
        if infos is not None:
            infos["flat_mask"] = (
                self._flat_mask_for_transition
                if self._flat_mask_for_transition is not None
                else flat_mask
            )
            try:
                cmd = self._isaac_env().command_manager.get_term("motion")
                motion_ids = getattr(cmd, "motion_ids", None)
                if torch.is_tensor(motion_ids):
                    infos["motion_ids"] = motion_ids.detach().clone()
            except Exception:  # noqa: BLE001
                pass

        return flatten_perceptive_obs(actor_obs, self._perceptive_obs_cfg).to(
            obs.device
        )

    def _record_current_raw_action_condition(self, command):
        """Current sampled SONIC + residual, BEFORE execution scale/offset/clip."""
        self.alg.record_current_action_condition(command.detach())

    def _record_rssm_pd_target(self, command):
        """RSSM transition consumes the previous EXECUTED target, not the mean."""
        base = self._isaac_env()
        wrapped = self.env._env if isinstance(self.env, _DeltaHToJointEnv) else self.env
        cap = getattr(wrapped, "clip_actions", None)
        executed = (
            command.detach() if cap is None else command.detach().clamp(-cap, cap)
        )
        term = base.action_manager.get_term("JointPositionAction")
        target = executed * term._scale + term._offset
        if term.cfg.clip is not None:
            target = torch.clamp(target, min=term._clip[..., 0], max=term._clip[..., 1])
        self.alg.record_rssm_command(target)

    def _optimization_rollout_labels(self) -> dict[str, torch.Tensor]:
        """Labels aligned with the policy observation just used for one action.

        KeyBody Guidance has no continuously updated FootholdActual ``need``
        signal. Its TCRS ``control_intent`` is the semantically honest proxy
        for correction demand, so it is stored as a continuous magnitude and
        bucketed later without pretending that it is an event gate.
        """
        actor_obs = self._last_actor_obs
        if not isinstance(actor_obs, dict):
            return {}
        labels: dict[str, torch.Tensor] = {}
        if getattr(self.alg, "mean_smoothing_enabled", False):
            # Clone BEFORE env.step: resets mutate command tensors in place.
            # Dataset ids also distinguish motion-library reloads from local id reuse.
            cmd = self._isaac_env().command_manager.get_term("motion")
            dataset_ids = cmd.motion_lib.get_motion_ids_in_dataset(cmd.motion_ids)
            labels["mean_smoothing_identity"] = (
                torch.stack(
                    (
                        dataset_ids.to(cmd.time_steps.device),
                        cmd.motion_start_time_steps,
                        cmd.time_steps,
                    ),
                    dim=-1,
                )
                .detach()
                .long()
                .clone()
            )
            labels["mean_smoothing_ref_speed"] = (
                torch.linalg.vector_norm(cmd.anchor_lin_vel_w[:, :2], dim=-1)
                .detach()
                .clone()
            )
            include = getattr(cmd, "tcrs_train_include", None)
            if torch.is_tensor(include):
                labels["mean_smoothing_train_include"] = include.detach().bool().clone()
        intent = actor_obs.get("control_intent")
        if torch.is_tensor(intent) and intent.ndim >= 2:
            flat_intent = intent.detach().float().reshape(intent.shape[0], -1)
            adapt_end = 9 if flat_intent.shape[-1] >= 37 else 6
            if flat_intent.shape[-1] >= adapt_end:
                vectors = flat_intent[:, :adapt_end].reshape(intent.shape[0], -1, 3)
                labels["optimization_adapt_intent_norm"] = vectors.norm(dim=-1).amax(
                    dim=-1
                )
            relevance = _kb_v3_relevance_from_control_intent(intent)
            if relevance is not None:
                labels["optimization_tcrs_relevance_gate"] = relevance
            waist_gate = _waist_rp_authority_gate_from_control_intent(
                intent, _relative_tilt_from_env(self._isaac_env())
            )
            if waist_gate is not None:
                labels["optimization_tcrs_waist_authority_gate"] = waist_gate
            self._accumulate_perceptive_diagnostics(intent, actor_obs)
        event = actor_obs.get("contact_event")
        if torch.is_tensor(event) and event.ndim >= 2:
            flat = event.detach().reshape(event.shape[0], -1)
            if flat.shape[-1] >= 13:
                labels["optimization_flight"] = (flat[:, 0] > 0.5) | (flat[:, 12] > 0.5)
        # Sticky Phase-A validity for PPO masking (set at reset; read pre-step).
        try:
            cmd = self._isaac_env().command_manager.get_term("motion")
            include = getattr(cmd, "tcrs_train_include", None)
            if torch.is_tensor(include):
                labels["optimization_tcrs_train_include"] = include.detach().bool()
        except Exception:
            pass
        return labels

    def _accumulate_perceptive_diagnostics(
        self, intent: torch.Tensor, actor_obs: dict[str, torch.Tensor]
    ) -> None:
        """Accumulate rollout diagnostics without changing PPO updates."""
        policy = getattr(self, "policy", None)
        if policy is None:
            policy = getattr(getattr(self, "alg", None), "policy", None)
        adaptor = getattr(getattr(policy, "actor_module", None), "adaptor", None)
        diag = getattr(adaptor, "last_diagnostics", None)
        if not isinstance(diag, dict):
            return
        residual = diag.get("action_residual_mean")
        if not torch.is_tensor(residual) or residual.shape[0] != intent.shape[0]:
            return
        values: dict[str, torch.Tensor] = {
            "intent_gate_abs_mean": diag["intent_gate_abs_mean"],
            "action_gate_abs_mean": diag["action_gate_abs_mean"],
            "intent_residual_norm": diag["intent_residual_norm"],
            "action_residual_norm": diag["action_residual_norm"],
            "action_residual_over_sonic": diag["action_residual_over_sonic"],
        }
        relevance = _kb_v3_relevance_from_control_intent(intent)
        residual_abs = residual.detach().abs().mean(dim=-1)
        if relevance is not None:
            low = relevance.detach().mean(dim=-1) < 0.2
            values["low_relevance_action_residual"] = (
                residual_abs[low].mean() if low.any() else residual_abs.new_zeros(())
            )
        else:
            values["low_relevance_action_residual"] = residual_abs.new_zeros(())
        event = actor_obs.get("contact_event")
        flight = (
            (
                (event.reshape(event.shape[0], -1)[:, 0] > 0.5)
                | (event.reshape(event.shape[0], -1)[:, 12] > 0.5)
            )
            if torch.is_tensor(event)
            and event.reshape(event.shape[0], -1).shape[-1] >= 13
            else torch.zeros_like(residual_abs, dtype=torch.bool)
        )
        high = (
            (relevance.detach().mean(dim=-1) >= 0.5)
            if relevance is not None
            else torch.zeros_like(flight)
        )
        high_flight = high & flight
        values["high_relevance_flight_action_residual"] = (
            residual_abs[high_flight].mean()
            if high_flight.any()
            else residual_abs.new_zeros(())
        )
        risk = intent.detach().reshape(intent.shape[0], -1)[:, 37:39].amax(dim=-1)
        high_risk = risk >= 0.5
        values["stance_risk_action_residual"] = (
            residual_abs[high_risk].mean()
            if high_risk.any()
            else residual_abs.new_zeros(())
        )
        acc = getattr(self, "_perceptive_rollout_diag", None)
        if acc is None:
            acc = self._perceptive_rollout_diag = {}
        for key, value in values.items():
            total, count = acc.get(key, (0.0, 0))
            acc[key] = (total + float(value.detach().float().item()), count + 1)
