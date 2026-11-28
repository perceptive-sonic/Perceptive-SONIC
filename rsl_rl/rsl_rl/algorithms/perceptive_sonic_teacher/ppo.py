# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""PPO for the residual Teacher policy.

The optimizer updates the perception encoder, residual adaptor, critic, and
optional action standard deviation. The frozen SONIC model supplies base
actions; PPO evaluates actions and KL in residual space.
"""

from __future__ import annotations

import inspect
import math
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import (
    G1_29DOF_JOINT_ORDER,
    resolve_upper_waist_active_indices,
)
from rsl_rl.modules.perceptive_sonic_teacher.losses import (
    PerceptiveSonicTeacherLossRegistry,
    token_change_rate,
)


def _flatten_time_env(tensor: torch.Tensor) -> torch.Tensor:
    """``(T, N, ...)`` → ``(T*N, ...)`` so feedforward aux losses keep dim-0 = sample."""
    if torch.is_tensor(tensor) and tensor.ndim >= 3:
        return tensor.reshape(tensor.shape[0] * tensor.shape[1], *tensor.shape[2:])
    return tensor


def _resolve_upper_waist_indices(policy) -> list[int] | None:
    """Map waist∪arm joints onto the action difference used by the aux loss.

    Delta-a uses its active residual axis; absolute-a uses the full 29-joint
    ``a_cmd - a_sonic`` axis. Both must use Isaac articulation order, never SDK
    order. Latent delta-h has no joint-wise upper/waist interpretation.
    """
    residual_mode = str(getattr(policy, "residual_mode", "") or "").strip().lower()
    if residual_mode not in ("delta_a", "absolute_a"):
        return None
    names = tuple(getattr(policy, "delta_a_active_joint_names", ()) or ())
    if not names:
        actor = getattr(policy, "actor_module", None)
        names = tuple(getattr(actor, "delta_a_active_joint_names", ()) or ())
    if residual_mode == "absolute_a" and names != G1_29DOF_JOINT_ORDER:
        raise ValueError(
            "absolute_a upper/waist regularization requires the full G1 29-joint "
            "action axis in Isaac articulation order"
        )
    if not names:
        return None
    return resolve_upper_waist_active_indices(names)


class PerceptiveSonicTeacherPPO(PPO):
    """Teacher PPO on continuous residual actions with trainable-only Adam.

    Dual LR (actor vs critic) + optional KL-adaptive *actor* LR. Surrogate / KL /
    entropy use the residual Gaussian; see ``PerceptiveSonicTeacherPPOCfg``.
    """

    def __init__(
        self,
        policy,
        learning_rate=2.0e-5,
        critic_learning_rate: float = 1.0e-3,
        adaptive_lr_min: float = 1.0e-5,
        adaptive_lr_max: float = 2.0e-4,
        residual_magnitude_coef: float = 1.0e-1,
        residual_velocity_coef: float = 0.0,
        residual_acceleration_coef: float = 0.0,
        flat_identity_coef: float = 1.0e-2,
        # When >0, route identity aux through ``flat_idle_identity`` (flat ∪ idle
        # EMA gate assembled by the runner) instead of plain ``flat_identity``.
        # Coef magnitude still comes from ``flat_identity_coef``.
        idle_identity_max_ema_lin_vel_xy: float = 0.0,
        idle_identity_ema_tau_s: float = 0.20,
        upper_waist_residual_magnitude_coef: float = 0.0,
        flat_height_var_threshold: float = 1.0e-4,
        residual_magnitude_dim_weights: list[float] | None = None,
        tcrs_mean_identity_off_coef: float = 0.0,
        tcrs_mean_identity_on_coef: float = 0.0,
        tcrs_waist_mean_identity_off_coef: float = 0.0,
        tcrs_waist_mean_identity_on_coef: float = 0.0,
        enable_contact_predictor: bool = False,
        contact_predictor_lr: float = 1.0e-3,
        contact_predictor_epochs: int = 2,
        contact_predictor_batch_size: int = 4096,
        contact_predictor_tau_coef: float = 1.0,
        contact_predictor_rho_coef: float = 1.0,
        contact_predictor_unsafe_coef: float = 1.0,
        contact_predictor_unsafe_pos_weight: float = 4.0,
        contact_predictor_xy_unsafe_nll_coef: float = 1.0,
        correction_recon_coef: float = 0.0,
        correction_huber_delta: float = 0.05,
        # Shared-FSQ next-step dynamics prediction (shapes the FSQ latent).
        dynamics_pred_proprio_coef: float = 0.0,
        dynamics_pred_contact_coef: float = 0.0,
        dynamics_pred_foot_patch_coef: float = 0.0,
        # FootQ current sole-patch reconstruction.  This is distinct from the
        # shared-FSQ next-step dynamics head: it decodes the two live post-attn
        # contexts and thereby supervises TerrainCNN token selection directly.
        foot_patch_recon_coef: float = 0.0,
        foot_path_height_coef: float = 0.0,
        next_sole_height_coef: float = 0.0,
        next_contact_coef: float = 0.0,
        next_contact_transition_weight: float = 1.0,
        next_height_scan_coef: float = 0.0,
        next_foot_displacement_coef: float = 0.0,
        next_base_velocity_change_coef: float = 0.0,
        foot_displacement_scale: float = 0.02,
        base_linear_velocity_change_scale: float = 0.1,
        base_angular_velocity_change_scale: float = 0.5,
        proprio_velocity_coef: float = 0.0,
        mean_smoothing_residual_coef: float = 0.0,
        mean_smoothing_command_coef: float = 0.0,
        mean_smoothing_max_ref_speed: float = 0.10,
        gradient_diag_interval: int = 50,
        **kwargs,
    ):
        # Parent builds Adam(policy.parameters()). We rebuild on trainable params only.
        # Isaac Lab may inject schema keys (e.g. optimizer) that RSL-RL PPO rejects.
        ppo_param_names = {
            name
            for name, param in inspect.signature(PPO.__init__).parameters.items()
            if name != "self"
            and param.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        ppo_kwargs = {
            key: value for key, value in kwargs.items() if key in ppo_param_names
        }
        super().__init__(policy, learning_rate=learning_rate, **ppo_kwargs)
        if enable_contact_predictor or any(
            value != 0.0
            for value in (
                correction_recon_coef,
                dynamics_pred_proprio_coef,
                dynamics_pred_contact_coef,
                dynamics_pred_foot_patch_coef,
                foot_patch_recon_coef,
                foot_path_height_coef,
                next_sole_height_coef,
                next_contact_coef,
                next_height_scan_coef,
                next_foot_displacement_coef,
                next_base_velocity_change_coef,
                proprio_velocity_coef,
                mean_smoothing_residual_coef,
                mean_smoothing_command_coef,
            )
        ):
            raise ValueError(
                "Auxiliary predictors are not part of the released Teacher PPO"
            )
        self.mean_smoothing_residual_coef = float(mean_smoothing_residual_coef)
        self.mean_smoothing_command_coef = float(mean_smoothing_command_coef)
        self.mean_smoothing_max_ref_speed = float(mean_smoothing_max_ref_speed)
        if any(
            not math.isfinite(x) or x < 0
            for x in (
                self.mean_smoothing_residual_coef,
                self.mean_smoothing_command_coef,
                self.mean_smoothing_max_ref_speed,
            )
        ):
            raise ValueError(
                "Mean smoothing coefficients/threshold must be finite and nonnegative"
            )
        self.mean_smoothing_enabled = (
            self.mean_smoothing_residual_coef > 0
            or self.mean_smoothing_command_coef > 0
        )
        self._temporal_mean_pairs = None
        if self.mean_smoothing_enabled:
            actor = getattr(policy, "actor_module", None)
            if (
                policy.is_recurrent
                or getattr(actor, "residual_mode", None) != "delta_a"
                or getattr(actor, "a_sonic_history_length", 1) != 1
                or not callable(getattr(policy, "temporal_mean_forward", None))
            ):
                raise ValueError(
                    "Mean smoothing requires a supported feed-forward delta_a policy"
                )
            if self.symmetry:
                raise ValueError(
                    "Mean smoothing with symmetry is not implemented; do not mix unpaired augmentations"
                )
            if residual_velocity_coef != 0 or residual_acceleration_coef != 0:
                raise ValueError(
                    "Disable historical sampled-action velocity/acceleration aux with mean smoothing"
                )
        # ``learning_rate`` tracks the *actor* LR (logged / KL-adapted), like SONIC.
        self.learning_rate = float(learning_rate)
        self.critic_learning_rate = float(critic_learning_rate)
        self.adaptive_lr_min = float(adaptive_lr_min)
        self.adaptive_lr_max = float(adaptive_lr_max)
        self.flat_height_var_threshold = float(flat_height_var_threshold)
        self.flat_identity_coef = float(flat_identity_coef)
        self.idle_identity_max_ema_lin_vel_xy = float(idle_identity_max_ema_lin_vel_xy)
        self.idle_identity_ema_tau_s = float(idle_identity_ema_tau_s)
        self.tcrs_mean_identity_off_coef = float(tcrs_mean_identity_off_coef)
        self.tcrs_mean_identity_on_coef = float(tcrs_mean_identity_on_coef)
        self.tcrs_waist_mean_identity_off_coef = float(
            tcrs_waist_mean_identity_off_coef
        )
        self.tcrs_waist_mean_identity_on_coef = float(tcrs_waist_mean_identity_on_coef)
        if (
            self.tcrs_mean_identity_off_coef < self.tcrs_mean_identity_on_coef
            or self.tcrs_mean_identity_on_coef < 0.0
        ):
            raise ValueError(
                "TCRS mean identity requires off_coef >= on_coef >= 0; got "
                f"{self.tcrs_mean_identity_off_coef=}, {self.tcrs_mean_identity_on_coef=}"
            )
        if (
            self.tcrs_waist_mean_identity_off_coef
            < self.tcrs_waist_mean_identity_on_coef
            or self.tcrs_waist_mean_identity_on_coef < 0.0
        ):
            raise ValueError(
                "TCRS waist mean identity requires off_coef >= on_coef >= 0; got "
                f"{self.tcrs_waist_mean_identity_off_coef=}, {self.tcrs_waist_mean_identity_on_coef=}"
            )

        use_flat_idle = self.idle_identity_max_ema_lin_vel_xy > 0.0
        identity_coefs = {
            "flat_identity": 0.0 if use_flat_idle else self.flat_identity_coef,
            "flat_idle_identity": self.flat_identity_coef if use_flat_idle else 0.0,
        }
        self.loss_registry = PerceptiveSonicTeacherLossRegistry.build_default(
            {
                "residual_magnitude": residual_magnitude_coef,
                "residual_velocity": residual_velocity_coef,
                "residual_acceleration": residual_acceleration_coef,
                **identity_coefs,
                "upper_waist_residual_magnitude": upper_waist_residual_magnitude_coef,
            },
            residual_magnitude_dim_weights=residual_magnitude_dim_weights,
            upper_waist_active_indices=_resolve_upper_waist_indices(policy),
        )
        self.dynamics_pred_proprio_coef = float(dynamics_pred_proprio_coef)
        self.dynamics_pred_contact_coef = float(dynamics_pred_contact_coef)
        self.dynamics_pred_foot_patch_coef = float(dynamics_pred_foot_patch_coef)
        self.foot_patch_recon_coef = float(foot_patch_recon_coef)
        self.foot_path_height_coef = float(foot_path_height_coef)
        self.next_contact_transition_weight = float(next_contact_transition_weight)
        if (
            not math.isfinite(self.next_contact_transition_weight)
            or self.next_contact_transition_weight < 1
        ):
            raise ValueError("next_contact_transition_weight must be finite and >= 1")
        self.next_state_coefs = {
            "sole_height": float(next_sole_height_coef),
            "contact_logits": float(next_contact_coef),
            "height_scan": float(next_height_scan_coef),
        }
        if any(not math.isfinite(v) or v < 0 for v in self.next_state_coefs.values()):
            raise ValueError(
                "Next-state loss coefficients must be finite and non-negative"
            )
        self._enable_path_state_pred = any(
            v > 0 for v in self.next_state_coefs.values()
        )
        adaptor = getattr(getattr(policy, "actor_module", None), "adaptor", None)
        self.action_conditioned_prediction = bool(
            getattr(adaptor, "enable_action_conditioned_prediction", False)
        )
        self.physical_delta_coefs = {
            "foot_displacement": float(next_foot_displacement_coef),
            "base_velocity_change": float(next_base_velocity_change_coef),
        }
        self.physical_delta_scales = dict(
            foot_scale=float(foot_displacement_scale),
            linear_velocity_scale=float(base_linear_velocity_change_scale),
            angular_velocity_scale=float(base_angular_velocity_change_scale),
        )
        if any(
            not math.isfinite(v) or v < 0 for v in self.physical_delta_coefs.values()
        ):
            raise ValueError(
                "Physical delta coefficients must be finite and nonnegative"
            )
        if any(
            not math.isfinite(v) or v <= 0 for v in self.physical_delta_scales.values()
        ):
            raise ValueError("Physical delta scales must be finite and positive")
        if (
            any(self.physical_delta_coefs.values())
            and not self.action_conditioned_prediction
        ):
            raise ValueError("Physical delta losses require action-conditioned heads")
        self._enable_path_state_pred |= self.action_conditioned_prediction
        self._rollout_action_condition = None
        self._current_action_condition_ready = False
        self._rollout_next_path_state = None
        self._rollout_path_state_valid = None
        self.proprio_velocity_coef = float(proprio_velocity_coef)
        if self.proprio_velocity_coef < 0:
            raise ValueError("proprio_velocity_coef must be non-negative")
        if self.foot_path_height_coef < 0:
            raise ValueError("foot_path_height_coef must be non-negative")
        self._enable_dynamics_pred = (
            self.dynamics_pred_proprio_coef > 0.0
            or self.dynamics_pred_contact_coef > 0.0
            or self.dynamics_pred_foot_patch_coef > 0.0
        )
        if self._enable_path_state_pred and (
            self._enable_dynamics_pred or self.policy.is_recurrent
        ):
            raise ValueError(
                "Path/state prediction is a feedforward variant, separate from legacy FSQ dynamics"
            )
        if self._enable_path_state_pred:
            adaptor = getattr(getattr(policy, "actor_module", None), "adaptor", None)
            if getattr(adaptor, "foot_recon_target", None) != "future_path_height":
                raise ValueError(
                    "Next-state losses require the fused future_path_height network"
                )
            expected = 571 if self.action_conditioned_prediction else 539
            if int(policy.perceptive_obs_cfg.get("foot_scan_dim", 0)) != expected:
                raise ValueError(
                    f"Next-state losses require the {expected}-D privileged label layout"
                )
            if self.symmetry:
                raise ValueError(
                    "Path/state prediction requires explicitly paired symmetry labels; unsupported"
                )
        self._rollout_next_proprio: torch.Tensor | None = None
        self._rollout_next_contact: torch.Tensor | None = None
        self._rollout_next_foot_patch: torch.Tensor | None = None
        self._rollout_dynamics_valid: torch.Tensor | None = None
        # Motion-id at the *pre-step* obs used for act; updated after each stash.
        self._dyn_prev_motion_ids: torch.Tensor | None = None

        # Rollout-aligned aux buffers (allocated on first act).
        self._flat_masks: torch.Tensor | None = None
        self._delta_h_prev_buf: torch.Tensor | None = None
        self._delta_h_prev2_buf: torch.Tensor | None = None
        self._valid_vel_buf: torch.Tensor | None = None
        self._valid_acc_buf: torch.Tensor | None = None

        # Per-env running residual history (detached).
        self._running_delta_h: torch.Tensor | None = None
        self._running_delta_h_prev: torch.Tensor | None = None
        self._steps_since_reset: torch.Tensor | None = None

        self._pending_delta_h: torch.Tensor | None = None
        self._pending_delta_h_prev: torch.Tensor | None = None
        self._pending_delta_h_prev2: torch.Tensor | None = None
        self._pending_valid_vel: torch.Tensor | None = None
        self._pending_valid_acc: torch.Tensor | None = None
        self._pending_a_sonic_hist: torch.Tensor | None = None
        self._a_sonic_hist_buf: torch.Tensor | None = None
        self._prev_motion_ids: torch.Tensor | None = None

        actor_params = list(self._iter_actor_parameters())
        critic_params = list(self._iter_critic_parameters())
        if not actor_params and not critic_params:
            raise ValueError(
                "PerceptiveSonicTeacherPPO found no trainable parameters. "
                "Expected perceptive_encoder / adaptor / critic (and optional std)."
            )
        param_groups = []
        if actor_params:
            param_groups.append(
                {"params": actor_params, "lr": self.learning_rate, "name": "actor"}
            )
        if critic_params:
            param_groups.append(
                {
                    "params": critic_params,
                    "lr": self.critic_learning_rate,
                    "name": "critic",
                }
            )
        self.optimizer = optim.Adam(param_groups)
        self.enable_contact_predictor = bool(enable_contact_predictor)
        self.contact_predictor_lr = float(contact_predictor_lr)
        self.contact_predictor_epochs = int(contact_predictor_epochs)
        self.contact_predictor_batch_size = int(contact_predictor_batch_size)
        self.contact_predictor_tau_coef = float(contact_predictor_tau_coef)
        self.contact_predictor_rho_coef = float(contact_predictor_rho_coef)
        self.contact_predictor_unsafe_coef = float(contact_predictor_unsafe_coef)
        self.contact_predictor_unsafe_pos_weight = float(
            contact_predictor_unsafe_pos_weight
        )
        self.contact_predictor_xy_unsafe_nll_coef = float(
            contact_predictor_xy_unsafe_nll_coef
        )
        self.correction_recon_coef = float(correction_recon_coef)
        self.correction_huber_delta = float(correction_huber_delta)
        self.contact_predictor_optimizer = None
        self._pending_z_intent: torch.Tensor | None = None
        self._prev_z_intent: torch.Tensor | None = None
        self._z_temporal_sum = 0.0
        self._z_temporal_count = 0.0
        predictor = getattr(policy, "contact_predictor", None)
        if self.enable_contact_predictor and predictor is not None:
            self.contact_predictor_optimizer = optim.Adam(
                predictor.parameters(), lr=self.contact_predictor_lr
            )
        self._contact_pred_drain = None
        self._contact_pred_publish = None
        self._contact_label_store = None
        self._last_contact_pred_stats: dict[str, float] = {}
        self.gradient_diag_interval = max(int(gradient_diag_interval), 0)
        self._teacher_update_count = 0
        # Compact, checkpointable history of the *end-of-update* adaptive actor
        # LR.  This diagnoses a persistent floor rather than one unlucky batch.
        self._lr_floor_history: deque[float] = deque(maxlen=500)
        # Vectors are logged by the Teacher runner under Optimization/*, rather
        # than expanded into Loss/* and the console every PPO iteration.
        self._last_optimization_diagnostics: dict[str, object] = {}
        self._rollout_terrain_levels: torch.Tensor | None = None
        self._rollout_adapt_intent_norm: torch.Tensor | None = None
        self._rollout_flight: torch.Tensor | None = None
        # Per-leg relevance for the actor-mean identity loss: (T, N, 2).
        self._rollout_tcrs_relevance_gate: torch.Tensor | None = None
        # Waist roll/pitch authority: (T, N, 1) from stance-risk ∪ relative tilt.
        self._rollout_tcrs_waist_authority_gate: torch.Tensor | None = None
        # Invalid target states receive zero advantage.
        self._rollout_tcrs_train_include: torch.Tensor | None = None
        # ``RolloutStorage.compute_returns`` normalizes ``advantages`` for PPO.
        # Preserve this pre-normalization tensor for diagnostic-only statistics.
        self._raw_advantages: torch.Tensor | None = None

    def _apply_tcrs_train_include_mask(self) -> None:
        """Zero PPO advantages for envs whose Phase-A targets were invalid.

        Call after GAE (+ any group combine/normalize).  Re-normalizes remaining
        advantages so invalid episodes do not shrink the effective scale.
        """
        include = self._rollout_tcrs_train_include
        if include is None or self.storage is None:
            return
        adv = self.storage.advantages
        mask = include.to(device=adv.device, dtype=torch.bool)
        if mask.shape != adv.shape[:2]:
            raise RuntimeError(
                "tcrs_train_include shape mismatch: "
                f"{tuple(mask.shape)} vs advantages {tuple(adv.shape)}"
            )
        # Storage uses (T, N, 1); broadcast the env mask onto the last dim.
        if adv.ndim == 3 and adv.shape[-1] == 1:
            mask_adv = mask.unsqueeze(-1)
        else:
            mask_adv = mask
        excluded = int((~mask).sum().item())
        if excluded <= 0:
            self._last_optimization_diagnostics["tcrs_train_exclude_fraction"] = 0.0
            return
        adv[~mask_adv] = 0.0
        # Neutralize critic targets so invalid episodes contribute ~0 value loss.
        if self.storage.returns is not None and self.storage.values is not None:
            self.storage.returns[~mask_adv] = self.storage.values[~mask_adv]
        # Grouped GAE: per-head returns/advantages live outside storage.
        group_returns = getattr(self, "_group_returns", None)
        group_values = getattr(self, "_group_values", None)
        if (
            torch.is_tensor(group_returns)
            and torch.is_tensor(group_values)
            and group_returns.shape[:2] == mask.shape
        ):
            group_returns[~mask] = group_values[~mask]
        group_advantages = getattr(self, "_group_advantages", None)
        if (
            torch.is_tensor(group_advantages)
            and group_advantages.shape[:2] == mask.shape
        ):
            group_advantages[~mask] = 0.0
        kept = adv[mask_adv]
        if kept.numel() > 1 and not self.normalize_advantage_per_mini_batch:
            mean = kept.mean()
            std = kept.std(unbiased=False).clamp_min(1e-8)
            adv[mask_adv] = (kept - mean) / std
        frac = float(excluded) / float(mask.numel())
        self._last_optimization_diagnostics["tcrs_train_exclude_fraction"] = frac

    def _iter_actor_parameters(self):
        """Encoder, adaptor and action-standard-deviation parameters."""
        policy = self.policy
        if hasattr(policy, "actor_module"):
            yield from policy.actor_module.perceptive_encoder.parameters()
            yield from policy.actor_module.adaptor.parameters()
        if (
            getattr(policy, "noise_std_type", "scalar") == "scalar"
            and hasattr(policy, "std")
            and policy.std.requires_grad
        ):
            yield policy.std
        elif (
            getattr(policy, "noise_std_type", None) == "log"
            and hasattr(policy, "log_std")
            and policy.log_std.requires_grad
        ):
            yield policy.log_std

    def _iter_critic_parameters(self):
        policy = self.policy
        if hasattr(policy, "critic"):
            yield from policy.critic.parameters()

    def _iter_trainable_parameters(self):
        yield from self._iter_actor_parameters()
        yield from self._iter_critic_parameters()

    def _minibatch_values(self) -> torch.Tensor:
        return self.storage.values

    def _minibatch_returns(self) -> torch.Tensor:
        return self.storage.returns

    def _minibatch_group_advantages(self) -> torch.Tensor | None:
        """Unnormalized per-head GAE for occasional policy-gradient diagnostics."""
        return None

    def _evaluate_for_update(self, critic_obs_batch, masks_batch, hidden_states):
        return self.policy.evaluate(
            critic_obs_batch, masks=masks_batch, hidden_states=hidden_states
        )

    def _set_actor_learning_rate(self, lr: float) -> None:
        self.learning_rate = float(lr)
        for param_group in self.optimizer.param_groups:
            if param_group.get("name", "actor") == "actor":
                param_group["lr"] = self.learning_rate

    def _set_critic_learning_rate(self, lr: float) -> None:
        self.critic_learning_rate = float(lr)
        for param_group in self.optimizer.param_groups:
            if param_group.get("name") == "critic":
                param_group["lr"] = self.critic_learning_rate

    def _adapt_actor_learning_rate_from_kl(self, kl_mean: torch.Tensor) -> None:
        """SONIC-style adaptive actor LR in ``[adaptive_lr_min, adaptive_lr_max]``."""
        if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
                self.learning_rate = max(self.adaptive_lr_min, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                self.learning_rate = min(self.adaptive_lr_max, self.learning_rate * 1.5)
        if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
        self._set_actor_learning_rate(self.learning_rate)

    def optimization_diagnostics_state_dict(self) -> dict[str, list[float]]:
        """Small persistent state needed for LR-floor rolling fractions."""
        return {"lr_floor_history": list(self._lr_floor_history)}

    def load_optimization_diagnostics_state_dict(self, state: dict | None) -> None:
        self._lr_floor_history.clear()
        if not isinstance(state, dict):
            return
        values = state.get("lr_floor_history", ())
        for value in values:
            try:
                self._lr_floor_history.append(float(value))
            except (TypeError, ValueError):
                continue

    @staticmethod
    def _finite_flat(tensor: torch.Tensor) -> torch.Tensor:
        values = tensor.detach().reshape(-1).float()
        return values[torch.isfinite(values)]

    @staticmethod
    def _masked_logstd_surrogate_gradient(
        surrogate_per_sample: torch.Tensor,
        sample_mask: torch.Tensor,
        std_param: torch.Tensor,
        std_vector: torch.Tensor,
        *,
        direct_std: bool,
    ) -> torch.Tensor | None:
        """Conditional mean ``dL/dlogσ`` for one diagnostic state bucket.

        This is deliberately called on at most one minibatch per diagnostic
        interval. It measures the surrogate's conditional preference, without
        changing the optimizer graph or multiplying normal training cost.
        """
        losses = surrogate_per_sample.reshape(-1)
        mask = (
            sample_mask.detach().reshape(-1).to(device=losses.device, dtype=torch.bool)
        )
        if mask.numel() != losses.numel() or int(mask.sum().item()) < 128:
            return None
        grad = torch.autograd.grad(
            losses[mask].mean(), std_param, retain_graph=True, allow_unused=True
        )[0]
        if grad is None:
            return None
        grad = grad.detach().float()
        return grad * std_vector if direct_std else grad

    def _rollout_value_diagnostics(self) -> dict[str, float]:
        """Pre-update advantage/critic quality from the just-collected rollout."""
        if self.storage is None:
            return {}
        advantages_source = self._raw_advantages
        if advantages_source is None:
            advantages_source = self.storage.advantages
        advantages = self._finite_flat(advantages_source)
        stats: dict[str, float] = {}
        if advantages.numel() > 0:
            stats["advantage_std"] = float(advantages.std(unbiased=False).item())
            stats["advantage_p90"] = float(torch.quantile(advantages, 0.90).item())
            stats["advantage_p99"] = float(torch.quantile(advantages, 0.99).item())
        # Values/returns retain matching rollout layout.  Do not use the
        # independently filtered vectors above for explained variance.
        error = (
            (self.storage.returns - self.storage.values).detach().reshape(-1).float()
        )
        target = self.storage.returns.detach().reshape(-1).float()
        valid = torch.isfinite(error) & torch.isfinite(target)
        if int(valid.sum().item()) > 1:
            target_values = target[valid]
            stats["return_mean"] = float(target_values.mean().item())
            stats["return_std"] = float(target_values.std(unbiased=False).item())
            stats["return_p90"] = float(torch.quantile(target_values, 0.90).item())
            stats["return_p99"] = float(torch.quantile(target_values, 0.99).item())
            # For KB's single critic, GAE return is exactly the critic target.
            # Keep a separately named scalar so the diagnostic stays correct
            # if the return summary later changes meaning.
            stats["critic_target_std"] = stats["return_std"]
            target_var = target[valid].var(unbiased=False)
            if float(target_var.item()) > 1.0e-12:
                stats["explained_variance"] = float(
                    (1.0 - error[valid].var(unbiased=False) / target_var).item()
                )
        levels = self._rollout_terrain_levels
        if (
            torch.is_tensor(levels)
            and levels.shape[:2] == self.storage.returns.shape[:2]
        ):
            target_by_step = (
                self.storage.returns.detach()
                .reshape(
                    self.storage.returns.shape[0], self.storage.returns.shape[1], -1
                )[..., 0]
                .float()
            )
            level_flat = levels.detach().reshape(-1).long()
            target_flat = target_by_step.reshape(-1)
            valid_level = torch.isfinite(target_flat) & (level_flat >= 0)
            by_level: dict[int, tuple[float, float]] = {}
            for level in torch.unique(level_flat[valid_level]).tolist():
                mask = valid_level & (level_flat == int(level))
                values_at_level = target_flat[mask]
                if values_at_level.numel() == 0:
                    continue
                by_level[int(level)] = (
                    float(values_at_level.mean().item()),
                    float(values_at_level.std(unbiased=False).item()),
                )
            stats["return_by_terrain_level"] = by_level  # type: ignore[assignment]
        return stats

    def compute_returns(self, last_critic_obs):
        """Keep raw GAE before PPO's storage-level advantage normalization."""
        super().compute_returns(last_critic_obs)
        # Snapshot pre-mask GAE residuals for diagnostics, then drop invalids.
        if self.storage is not None:
            self._raw_advantages = (
                (self.storage.returns - self.storage.values).detach().clone()
            )
        self._apply_tcrs_train_include_mask()

    def _ensure_aux_storage(self, delta_h: torch.Tensor):
        if self._flat_masks is not None:
            return
        if self.storage is None:
            raise RuntimeError(
                "Rollout storage must be initialized before Teacher aux buffers."
            )
        t = self.storage.num_transitions_per_env
        n = self.storage.num_envs
        latent_shape = tuple(delta_h.shape[1:])
        device = self.device
        self._flat_masks = torch.zeros(t, n, 1, device=device)
        self._delta_h_prev_buf = torch.zeros(t, n, *latent_shape, device=device)
        self._delta_h_prev2_buf = torch.zeros(t, n, *latent_shape, device=device)
        self._valid_vel_buf = torch.zeros(t, n, 1, device=device)
        self._valid_acc_buf = torch.zeros(t, n, 1, device=device)
        self._running_delta_h = torch.zeros(n, *latent_shape, device=device)
        self._running_delta_h_prev = torch.zeros(n, *latent_shape, device=device)
        self._steps_since_reset = torch.zeros(n, 1, device=device)

    def act(self, obs, critic_obs):
        """Sample ``Δh``; cache **sampled** residual for §14 aux (matches env exec)."""
        actions = super().act(obs, critic_obs)
        last = getattr(self.policy, "get_last_forward_output", lambda: None)()
        if last is None or "delta_h" not in last:
            return actions

        # ``actions`` is flat ``(B, latent_dim)``; reshape to adaptor layout for aux.
        delta_h = actions.detach().reshape_as(last["delta_h"])
        self._ensure_aux_storage(delta_h)
        assert self._running_delta_h is not None
        assert self._steps_since_reset is not None

        self._pending_delta_h = delta_h
        self._pending_delta_h_prev = self._running_delta_h.clone()
        self._pending_delta_h_prev2 = self._running_delta_h_prev.clone()
        self._pending_valid_vel = (self._steps_since_reset >= 1).float()
        self._pending_valid_acc = (self._steps_since_reset >= 2).float()
        z_intent = last.get("z_intent")
        if torch.is_tensor(z_intent):
            self._pending_z_intent = z_intent.detach()
        a_hist = last.get("a_sonic_hist")
        if torch.is_tensor(a_hist) and a_hist.shape[-1] > int(
            getattr(self.policy.actor_module, "num_joint_actions", a_hist.shape[-1])
        ):
            # Cache multi-frame history; a single frame equals the base action.
            self._pending_a_sonic_hist = a_hist.detach()
            if self._a_sonic_hist_buf is None and self.storage is not None:
                self._a_sonic_hist_buf = torch.zeros(
                    self.storage.num_transitions_per_env,
                    self.storage.num_envs,
                    int(a_hist.shape[-1]),
                    device=self.device,
                )
        else:
            self._pending_a_sonic_hist = None
        return actions

    def process_env_step(self, rewards, dones, infos):
        if self.mean_smoothing_enabled:
            from .mean_smoothing import TemporalMeanPairs

            if self._temporal_mean_pairs is None:
                self._temporal_mean_pairs = TemporalMeanPairs(self.storage)
            self._temporal_mean_pairs.record(self.storage.step, infos)
        terrain_levels = infos.get("optimization_terrain_level")
        if torch.is_tensor(terrain_levels) and self.storage is not None:
            if self._rollout_terrain_levels is None:
                self._rollout_terrain_levels = torch.full(
                    (self.storage.num_transitions_per_env, self.storage.num_envs),
                    -1,
                    device=self.device,
                    dtype=torch.long,
                )
            self._rollout_terrain_levels[self.storage.step].copy_(
                terrain_levels.to(device=self.device, dtype=torch.long).reshape(-1)
            )
        adapt_intent_norm = infos.get("optimization_adapt_intent_norm")
        if torch.is_tensor(adapt_intent_norm) and self.storage is not None:
            if self._rollout_adapt_intent_norm is None:
                self._rollout_adapt_intent_norm = torch.full(
                    (self.storage.num_transitions_per_env, self.storage.num_envs),
                    float("nan"),
                    device=self.device,
                )
            self._rollout_adapt_intent_norm[self.storage.step].copy_(
                adapt_intent_norm.to(device=self.device, dtype=torch.float).reshape(-1)
            )
        flight = infos.get("optimization_flight")
        if torch.is_tensor(flight) and self.storage is not None:
            if self._rollout_flight is None:
                self._rollout_flight = torch.zeros(
                    (self.storage.num_transitions_per_env, self.storage.num_envs),
                    device=self.device,
                    dtype=torch.bool,
                )
            self._rollout_flight[self.storage.step].copy_(
                flight.to(device=self.device, dtype=torch.bool).reshape(-1)
            )
        if self._enable_dynamics_pred and self.storage is not None:
            self._stash_dynamics_prediction_targets(infos, dones)
        if self._enable_path_state_pred and self.storage is not None:
            self._stash_path_state_targets(infos, dones)
        relevance_gate = infos.get("optimization_tcrs_relevance_gate")
        if torch.is_tensor(relevance_gate) and self.storage is not None:
            gate = relevance_gate.to(device=self.device, dtype=torch.float)
            if gate.ndim != 2 or gate.shape != (self.storage.num_envs, 2):
                raise ValueError(
                    "optimization_tcrs_relevance_gate must have shape "
                    f"(num_envs, 2), got {tuple(gate.shape)}"
                )
            if self._rollout_tcrs_relevance_gate is None:
                self._rollout_tcrs_relevance_gate = torch.zeros(
                    self.storage.num_transitions_per_env,
                    self.storage.num_envs,
                    2,
                    device=self.device,
                )
            self._rollout_tcrs_relevance_gate[self.storage.step].copy_(gate)
        waist_gate = infos.get("optimization_tcrs_waist_authority_gate")
        if torch.is_tensor(waist_gate) and self.storage is not None:
            wg = waist_gate.to(device=self.device, dtype=torch.float)
            if wg.ndim == 1:
                wg = wg.unsqueeze(-1)
            if wg.ndim != 2 or wg.shape != (self.storage.num_envs, 1):
                raise ValueError(
                    "optimization_tcrs_waist_authority_gate must have shape "
                    f"(num_envs, 1), got {tuple(wg.shape)}"
                )
            if self._rollout_tcrs_waist_authority_gate is None:
                self._rollout_tcrs_waist_authority_gate = torch.zeros(
                    self.storage.num_transitions_per_env,
                    self.storage.num_envs,
                    1,
                    device=self.device,
                )
            self._rollout_tcrs_waist_authority_gate[self.storage.step].copy_(wg)
        train_include = infos.get("optimization_tcrs_train_include")
        if torch.is_tensor(train_include) and self.storage is not None:
            if self._rollout_tcrs_train_include is None:
                self._rollout_tcrs_train_include = torch.ones(
                    (self.storage.num_transitions_per_env, self.storage.num_envs),
                    device=self.device,
                    dtype=torch.bool,
                )
            self._rollout_tcrs_train_include[self.storage.step].copy_(
                train_include.to(device=self.device, dtype=torch.bool).reshape(-1)
            )
        if (
            self._flat_masks is not None
            and self._pending_delta_h is not None
            and self._pending_delta_h_prev is not None
            and self._pending_delta_h_prev2 is not None
        ):
            step = self.storage.step
            flat_mask = infos.get("flat_mask")
            if flat_mask is None:
                flat_mask = torch.zeros(self.storage.num_envs, 1, device=self.device)
            else:
                flat_mask = flat_mask.to(self.device)
                if flat_mask.ndim == 1:
                    flat_mask = flat_mask.unsqueeze(-1)

            self._flat_masks[step].copy_(flat_mask)
            self._delta_h_prev_buf[step].copy_(self._pending_delta_h_prev)
            self._delta_h_prev2_buf[step].copy_(self._pending_delta_h_prev2)
            self._valid_vel_buf[step].copy_(self._pending_valid_vel)
            self._valid_acc_buf[step].copy_(self._pending_valid_acc)
            if (
                self._a_sonic_hist_buf is not None
                and self._pending_a_sonic_hist is not None
                and self._pending_a_sonic_hist.shape[-1]
                == self._a_sonic_hist_buf.shape[-1]
            ):
                self._a_sonic_hist_buf[step].copy_(self._pending_a_sonic_hist)

            # Advance per-env residual history; clear on episode end.
            dones_f = dones.to(device=self.device, dtype=torch.float32).view(-1, 1)
            not_done = 1.0 - dones_f
            expand = [1] * (self._pending_delta_h.ndim - 1)
            not_done_dh = not_done.view(-1, *expand)

            self._running_delta_h_prev = self._running_delta_h * not_done_dh
            self._running_delta_h = self._pending_delta_h * not_done_dh
            self._steps_since_reset = (self._steps_since_reset + 1.0) * not_done

        if self._pending_z_intent is not None:
            z_now = self._pending_z_intent
            dones_f = dones.to(device=self.device, dtype=torch.float32).view(-1, 1)
            not_done = (1.0 - dones_f).view(-1)
            if (
                self._prev_z_intent is not None
                and self._prev_z_intent.shape == z_now.shape
            ):
                delta = (z_now - self._prev_z_intent).norm(dim=-1)
                self._z_temporal_sum += float((delta * not_done).sum().item())
                self._z_temporal_count += float(not_done.sum().item())
            self._prev_z_intent = z_now * not_done.view(-1, 1)
            self._pending_z_intent = None

        super().process_env_step(rewards, dones, infos)
        self._reset_hidden_on_motion_reload(infos)
        drain = getattr(self, "_contact_pred_drain", None)
        if callable(drain):
            batch = drain()
            if batch:
                store = getattr(self, "_contact_label_store", None)
                detached = {k: v.detach() for k, v in batch.items()}
                if not store:
                    self._contact_label_store = detached
                else:
                    self._contact_label_store = {
                        k: torch.cat((store[k], detached[k]), dim=0) for k in detached
                    }

    def record_current_action_condition(self, raw_command):
        """After current sampled residual composition, BEFORE execution scale/clip."""
        if not self.action_conditioned_prediction or self.storage is None:
            raise RuntimeError(
                "Action conditioning requires initialized rollout storage"
            )
        if self._current_action_condition_ready:
            raise RuntimeError("Action condition supplied twice without a transition")
        command = raw_command.detach().to(self.device)
        if (
            command.shape != (self.storage.num_envs, 29)
            or not torch.isfinite(command).all()
        ):
            raise ValueError("Expected finite current 29-D raw composed action")
        if self._rollout_action_condition is None:
            self._rollout_action_condition = command.new_zeros(
                self.storage.num_transitions_per_env, self.storage.num_envs, 29
            )
        self._rollout_action_condition[self.storage.step].copy_(command)
        adaptor = self.policy.actor_module.adaptor
        # The collection head is evaluated after sampling; update recomputes z
        # with gradients and reuses this exact recorded action, never a resample.
        adaptor.last_next_state_pred = adaptor.action_conditioned_predictor(
            adaptor.last_pre_trunk, command
        )
        self.policy.get_last_forward_output()["next_state_pred"] = (
            adaptor.last_next_state_pred
        )
        self.policy.get_last_forward_output()["foot_path_height_pred"] = (
            adaptor.last_next_state_pred["path_height"].reshape(-1, 2, 4)
        )
        self._current_action_condition_ready = True

    def _stash_path_state_targets(self, infos, dones) -> None:
        from rsl_rl.modules.perceptive_sonic_teacher.path_state_prediction import (
            transition_validity,
        )
        from rsl_rl.modules.perceptive_sonic_teacher.utils import (
            unflatten_perceptive_obs,
        )

        cfg = self.policy.perceptive_obs_cfg
        if (
            self.action_conditioned_prediction
            and not self._current_action_condition_ready
        ):
            raise RuntimeError(
                "Missing CURRENT action condition before env.step; previous action is not a fallback"
            )
        group = cfg.obs_groups.get("foot_scans", "foot_scans")
        following = infos.get("observations", {}).get(group)
        if not torch.is_tensor(following):
            raise RuntimeError(f"Missing next-state privileged group: {group}")
        following = (
            following.detach().to(self.device).reshape(self.storage.num_envs, -1)
        )
        current = unflatten_perceptive_obs(self.transition.observations, cfg)[
            "foot_scans"
        ]
        valid = transition_validity(current, following, dones.to(self.device))
        # Exclude current/next TCRS-invalid training samples, when supplied.
        optimization_valid = infos.get("optimization_tcrs_train_include")
        if torch.is_tensor(optimization_valid):
            valid &= optimization_valid.to(self.device).reshape(-1).bool()
        if self._rollout_next_path_state is None:
            shape = (self.storage.num_transitions_per_env, self.storage.num_envs)
            self._rollout_next_path_state = following.new_zeros(
                *shape, following.shape[-1]
            )
            self._rollout_path_state_valid = torch.zeros(
                *shape, device=self.device, dtype=torch.bool
            )
        self._rollout_next_path_state[self.storage.step].copy_(following)
        self._rollout_path_state_valid[self.storage.step].copy_(valid)
        self._current_action_condition_ready = False

    def _stash_dynamics_prediction_targets(self, infos, dones) -> None:
        """Store next-step proprio / contact / foot_patch for FSQ prediction loss.

        Temporal contract (aligned with ``storage.step`` before ``add_transitions``)::

            act(obs_t) → env.step → infos.observations = obs_{t+1}
            (Isaac auto-resets done envs *before* computing obs → reset state)
            stash at storage.step  # same slot that will hold obs_t / action_t
            valid = ~done & ~(motion_id changed)

        So ``valid=0`` drops any label that is a post-reset observation or a
        mid-episode clip discontinuity. Values are ``.copy_``'d so live Isaac
        buffers can be overwritten on the next step.
        """
        from rsl_rl.modules.perceptive_sonic_teacher.dynamics_prediction import (
            extract_proprio_latest_frame,
        )

        assert self.storage is not None
        grouped = infos.get("observations") or {}
        proprio = grouped.get("proprio_seq")
        foot_scans = grouped.get("foot_scans")
        foot_contact = grouped.get("foot_contact")
        missing = [
            name
            for name, tensor in (
                ("proprio_seq", proprio),
                ("foot_scans", foot_scans),
                ("foot_contact", foot_contact),
            )
            if not torch.is_tensor(tensor)
        ]
        if missing:
            raise RuntimeError(
                "FSQ dynamics prediction is enabled but env did not provide "
                f"infos['observations'] groups: {missing}. "
                "Ensure FootScansCfg / FootContactCfg are on the env ObservationsCfg."
            )
        obs_cfg = getattr(self.policy, "perceptive_obs_cfg", None)
        seq_len = int(getattr(obs_cfg, "sequence_length", 10))
        term_dims = tuple(
            int(d) for d in getattr(obs_cfg, "proprio_term_dims", (3, 29, 29, 29, 3))
        )
        next_proprio = extract_proprio_latest_frame(
            proprio.to(device=self.device),
            sequence_length=seq_len,
            proprio_term_dims=term_dims,
        ).detach()
        next_contact = (
            foot_contact.to(device=self.device, dtype=torch.float32)
            .reshape(self.storage.num_envs, -1)
            .detach()
        )
        next_patch = (
            foot_scans.to(device=self.device, dtype=torch.float32)
            .reshape(self.storage.num_envs, -1)
            .detach()
        )
        if next_contact.shape[-1] != 2:
            raise ValueError(
                f"foot_contact dim must be 2, got {next_contact.shape[-1]}"
            )
        # Isaac Lab: dones = terminated | truncated; returned obs is post-reset.
        done_mask = dones.to(device=self.device, dtype=torch.bool).reshape(-1)
        valid = (~done_mask).float()
        # Extra guard: clip/motion discontinuity without episode done.
        motion_ids = infos.get("motion_ids") if infos is not None else None
        if torch.is_tensor(motion_ids):
            mid = motion_ids.to(device=self.device).reshape(-1)
            if (
                self._dyn_prev_motion_ids is not None
                and self._dyn_prev_motion_ids.shape == mid.shape
            ):
                valid = valid * (mid == self._dyn_prev_motion_ids).to(
                    dtype=torch.float32
                )
            self._dyn_prev_motion_ids = mid.clone()
        step = self.storage.step
        if self._rollout_next_proprio is None:
            self._rollout_next_proprio = torch.zeros(
                self.storage.num_transitions_per_env,
                self.storage.num_envs,
                next_proprio.shape[-1],
                device=self.device,
            )
            self._rollout_next_contact = torch.zeros(
                self.storage.num_transitions_per_env,
                self.storage.num_envs,
                2,
                device=self.device,
            )
            self._rollout_next_foot_patch = torch.zeros(
                self.storage.num_transitions_per_env,
                self.storage.num_envs,
                next_patch.shape[-1],
                device=self.device,
            )
            self._rollout_dynamics_valid = torch.zeros(
                self.storage.num_transitions_per_env,
                self.storage.num_envs,
                device=self.device,
            )
        assert self._rollout_next_proprio is not None
        assert self._rollout_next_contact is not None
        assert self._rollout_next_foot_patch is not None
        assert self._rollout_dynamics_valid is not None
        self._rollout_next_proprio[step].copy_(next_proprio)
        self._rollout_next_contact[step].copy_(next_contact)
        self._rollout_next_foot_patch[step].copy_(next_patch)
        self._rollout_dynamics_valid[step].copy_(valid)

    def _mini_batch_generator_with_aux(self, num_mini_batches: int, num_epochs: int):
        """Same shuffle as RolloutStorage.mini_batch_generator, plus §14 targets."""
        assert self._flat_masks is not None
        storage = self.storage
        batch_size = storage.num_envs * storage.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(
            num_mini_batches * mini_batch_size, requires_grad=False, device=self.device
        )
        if callable(getattr(self, "sequence_training_indices", None)):
            indices = self.sequence_training_indices(num_mini_batches)

        observations = storage.observations.flatten(0, 1)
        if storage.privileged_observations is not None:
            privileged_observations = storage.privileged_observations.flatten(0, 1)
        else:
            privileged_observations = observations

        actions = storage.actions.flatten(0, 1)
        values = self._minibatch_values().flatten(0, 1)
        returns = self._minibatch_returns().flatten(0, 1)
        old_actions_log_prob = storage.actions_log_prob.flatten(0, 1)
        advantages = storage.advantages.flatten(0, 1)
        old_mu = storage.mu.flatten(0, 1)
        old_sigma = storage.sigma.flatten(0, 1)
        group_advantages = self._minibatch_group_advantages()
        if group_advantages is not None:
            group_advantages = group_advantages.flatten(0, 1)

        flat_masks = self._flat_masks.flatten(0, 1)
        delta_h_prev = self._delta_h_prev_buf.flatten(0, 1)
        delta_h_prev2 = self._delta_h_prev2_buf.flatten(0, 1)
        a_sonic_hist = (
            None
            if self._a_sonic_hist_buf is None
            else self._a_sonic_hist_buf.flatten(0, 1)
        )
        valid_vel = self._valid_vel_buf.flatten(0, 1)
        valid_acc = self._valid_acc_buf.flatten(0, 1)
        terrain_levels = (
            None
            if self._rollout_terrain_levels is None
            else self._rollout_terrain_levels.flatten(0, 1)
        )
        adapt_intent_norm = (
            None
            if self._rollout_adapt_intent_norm is None
            else self._rollout_adapt_intent_norm.flatten(0, 1)
        )
        flight = (
            None if self._rollout_flight is None else self._rollout_flight.flatten(0, 1)
        )
        relevance_gate = (
            None
            if self._rollout_tcrs_relevance_gate is None
            else self._rollout_tcrs_relevance_gate.flatten(0, 1)
        )
        waist_authority_gate = (
            None
            if self._rollout_tcrs_waist_authority_gate is None
            else self._rollout_tcrs_waist_authority_gate.flatten(0, 1)
        )
        next_proprio = (
            None
            if self._rollout_next_proprio is None
            else self._rollout_next_proprio.flatten(0, 1)
        )
        next_contact = (
            None
            if self._rollout_next_contact is None
            else self._rollout_next_contact.flatten(0, 1)
        )
        next_foot_patch = (
            None
            if self._rollout_next_foot_patch is None
            else self._rollout_next_foot_patch.flatten(0, 1)
        )
        dynamics_valid = (
            None
            if self._rollout_dynamics_valid is None
            else self._rollout_dynamics_valid.flatten(0, 1)
        )

        if self.rnd is not None:
            rnd_state = storage.rnd_state.flatten(0, 1)
        else:
            rnd_state = None

        for _epoch in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]
                if callable(getattr(self, "prepare_sequence_batch", None)):
                    self.prepare_sequence_batch(batch_idx)
                rnd_state_batch = (
                    rnd_state[batch_idx] if rnd_state is not None else None
                )
                yield (
                    observations[batch_idx],
                    privileged_observations[batch_idx],
                    actions[batch_idx],
                    values[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    old_actions_log_prob[batch_idx],
                    old_mu[batch_idx],
                    old_sigma[batch_idx],
                    (None, None),
                    None,
                    rnd_state_batch,
                    flat_masks[batch_idx],
                    delta_h_prev[batch_idx],
                    delta_h_prev2[batch_idx],
                    valid_vel[batch_idx],
                    valid_acc[batch_idx],
                    None if group_advantages is None else group_advantages[batch_idx],
                    None if terrain_levels is None else terrain_levels[batch_idx],
                    None if adapt_intent_norm is None else adapt_intent_norm[batch_idx],
                    None if flight is None else flight[batch_idx],
                    None if relevance_gate is None else relevance_gate[batch_idx],
                    None
                    if waist_authority_gate is None
                    else waist_authority_gate[batch_idx],
                    None if a_sonic_hist is None else a_sonic_hist[batch_idx],
                    None if next_proprio is None else next_proprio[batch_idx],
                    None if next_contact is None else next_contact[batch_idx],
                    None if next_foot_patch is None else next_foot_patch[batch_idx],
                    None if dynamics_valid is None else dynamics_valid[batch_idx],
                    None
                    if self._rollout_next_path_state is None
                    else (
                        self._rollout_next_path_state.flatten(0, 1)[batch_idx],
                        self._rollout_path_state_valid.flatten(0, 1)[batch_idx],
                        *(
                            (self._rollout_action_condition.flatten(0, 1)[batch_idx],)
                            if self.action_conditioned_prediction
                            else ()
                        ),
                    ),
                    None
                    if self._temporal_mean_pairs is None
                    else self._temporal_mean_pairs.batch(
                        storage, batch_idx, self.mean_smoothing_max_ref_speed
                    ),
                )

    def _reset_hidden_on_motion_reload(self, infos) -> None:
        """Clear GRU hidden when a clip reloads without an episode done."""
        if not getattr(self.policy, "is_recurrent", False):
            return
        motion_ids = None if infos is None else infos.get("motion_ids")
        if motion_ids is None or not torch.is_tensor(motion_ids):
            return
        motion_ids = motion_ids.to(device=self.device).reshape(-1)
        if self._prev_motion_ids is None or tuple(self._prev_motion_ids.shape) != tuple(
            motion_ids.shape
        ):
            self._prev_motion_ids = motion_ids.clone()
            return
        changed = (motion_ids != self._prev_motion_ids).to(dtype=motion_ids.dtype)
        self._prev_motion_ids.copy_(motion_ids)
        if bool((changed != 0).any()):
            self.policy.reset(changed)

    def _recurrent_mini_batch_generator_with_aux(
        self, num_mini_batches: int, num_epochs: int
    ):
        """Official padded-trajectory generator plus Teacher aux (env-sliced).

        Values/returns come from ``_minibatch_values/returns`` so GroupedGAE can
        feed per-head ``(T, N, K)`` targets. The stock storage generator only
        sees the summed 1-D buffers written for logging / advantage bookkeeping.
        """
        assert self._flat_masks is not None
        storage = self.storage
        mini_batch_size = storage.num_envs // num_mini_batches
        base = storage.recurrent_mini_batch_generator(num_mini_batches, num_epochs)
        group_values = self._minibatch_values()
        group_returns = self._minibatch_returns()
        group_advantages = self._minibatch_group_advantages()
        step = 0
        for batch in base:
            index = step % num_mini_batches
            start = index * mini_batch_size
            stop = (index + 1) * mini_batch_size
            step += 1
            # obs, priv, actions, values, advantages, returns, ...
            batch = list(batch)
            batch[3] = group_values[:, start:stop]
            batch[5] = group_returns[:, start:stop]
            yield (
                *batch,
                self._flat_masks[:, start:stop],
                self._delta_h_prev_buf[:, start:stop],
                self._delta_h_prev2_buf[:, start:stop],
                self._valid_vel_buf[:, start:stop],
                self._valid_acc_buf[:, start:stop],
                None if group_advantages is None else group_advantages[:, start:stop],
                None
                if self._rollout_terrain_levels is None
                else self._rollout_terrain_levels[:, start:stop],
                None
                if self._rollout_adapt_intent_norm is None
                else self._rollout_adapt_intent_norm[:, start:stop],
                None
                if self._rollout_flight is None
                else self._rollout_flight[:, start:stop],
                None
                if self._rollout_tcrs_relevance_gate is None
                else self._rollout_tcrs_relevance_gate[:, start:stop],
                None
                if self._rollout_tcrs_waist_authority_gate is None
                else self._rollout_tcrs_waist_authority_gate[:, start:stop],
                None
                if self._a_sonic_hist_buf is None
                else self._a_sonic_hist_buf[:, start:stop],
                None
                if self._rollout_next_proprio is None
                else self._rollout_next_proprio[:, start:stop],
                None
                if self._rollout_next_contact is None
                else self._rollout_next_contact[:, start:stop],
                None
                if self._rollout_next_foot_patch is None
                else self._rollout_next_foot_patch[:, start:stop],
                None
                if self._rollout_dynamics_valid is None
                else self._rollout_dynamics_valid[:, start:stop],
                None,  # Path/state prediction is explicitly feedforward-only.
                None,  # temporal mean smoothing deliberately rejects recurrent policies
            )

    def _group_policy_gradient_diagnostics(
        self,
        ratio: torch.Tensor,
        group_advantages: torch.Tensor | None,
    ) -> dict[str, float]:
        """Norms/cosines of per-head PPO policy gradients on one minibatch.

        This runs only at ``gradient_diag_interval`` and never changes ``.grad``.
        Legacy raw heads are normalized independently so the cosine diagnoses
        direction conflict rather than reward scale.  Rollout-balanced heads
        are used as stored, matching the V8 actor's actual relative inputs.
        """
        if group_advantages is None or group_advantages.shape[-1] < 2:
            return {}
        params = [p for p in self._iter_actor_parameters() if p.requires_grad]
        if not params:
            return {}
        names = tuple(getattr(self, "_group_names", ()))
        if len(names) != int(group_advantages.shape[-1]):
            names = tuple(f"head_{i}" for i in range(group_advantages.shape[-1]))
        ratio_flat = ratio.reshape(-1)
        gradients: dict[str, tuple[torch.Tensor | None, ...]] = {}
        stats: dict[str, float] = {}
        for index, name in enumerate(names):
            advantage = group_advantages[..., index].reshape(-1)
            if advantage.numel() != ratio_flat.numel():
                return {}
            if not getattr(self, "balance_group_advantages", False):
                advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(
                    1.0e-8
                )
            group_loss = -(advantage.detach() * ratio_flat).mean()
            grads = torch.autograd.grad(
                group_loss,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            gradients[name] = grads
            norm_sq = sum(
                float(g.detach().float().square().sum().item())
                for g in grads
                if g is not None
            )
            stats[f"policy_grad_{name}_norm"] = norm_sq**0.5
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                dot = 0.0
                for gl, gr in zip(gradients[left], gradients[right], strict=True):
                    if gl is not None and gr is not None:
                        dot += float(
                            (gl.detach().float() * gr.detach().float()).sum().item()
                        )
                denom = (
                    stats[f"policy_grad_{left}_norm"]
                    * stats[f"policy_grad_{right}_norm"]
                )
                stats[f"policy_grad_cos_{left}_{right}"] = dot / max(denom, 1.0e-12)
        return stats

    def update(self):  # noqa: C901
        """PPO update with doc §14 residual auxiliary losses."""
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None
        mean_aux = {name: 0.0 for name in self.loss_registry.loss_fns}
        mean_token_change = 0.0
        mean_residual_l2 = 0.0
        mean_tcrs_mean_identity = 0.0
        tcrs_mean_identity_gate_sum = 0.0
        tcrs_mean_identity_lambda_sum = 0.0
        mean_tcrs_waist_mean_identity = 0.0
        tcrs_waist_authority_gate_sum = 0.0
        tcrs_waist_identity_lambda_sum = 0.0
        mean_correction_recon = 0.0
        mean_z_intent_norm = 0.0
        decoder_grad_norm_sum = 0.0
        ppo_actor_grad_norm_sum = 0.0
        correction_update_count = 0
        kl_sum = 0.0
        kl_count = 0
        kl_samples: list[torch.Tensor] = []
        kl_mu_sum = 0.0
        kl_sigma_sum = 0.0
        kl_dim_sum: torch.Tensor | None = None
        kl_dim_count = 0
        kl_epoch_sum = [0.0 for _ in range(self.num_learning_epochs)]
        kl_epoch_count = [0 for _ in range(self.num_learning_epochs)]
        pre_update_kl = None
        minibatch_kl_means: list[float] = []
        adaptive_lr_down_triggers = 0
        adaptive_lr_up_triggers = 0
        clip_fraction_sum = 0.0
        actor_grad_norm_sum = 0.0
        std_grad_norm_sum = 0.0
        update_count = 0
        group_grad_stats: dict[str, float] = {}
        rollout_value_stats = self._rollout_value_diagnostics()
        std_sum: torch.Tensor | None = None
        delta_mu_abs_sum: torch.Tensor | None = None
        delta_mu_over_std_sum: torch.Tensor | None = None
        kl_mu_dim_sum: torch.Tensor | None = None
        surrogate_logstd_grad_sum: torch.Tensor | None = None
        entropy_logstd_grad_sum: torch.Tensor | None = None
        per_joint_count = 0
        conditional_logstd_grad: dict[str, torch.Tensor] = {}
        conditional_logstd_weight: dict[str, int] = {}

        if self._flat_masks is None:
            # No Teacher forwards recorded this rollout (should not happen in normal training).
            return super().update()

        if self.policy.is_recurrent:
            generator = self._recurrent_mini_batch_generator_with_aux(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self._mini_batch_generator_with_aux(
                self.num_mini_batches, self.num_learning_epochs
            )

        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
            flat_mask_batch,
            delta_h_prev_batch,
            delta_h_prev2_batch,
            valid_vel_batch,
            valid_acc_batch,
            group_advantages_batch,
            terrain_levels_batch,
            adapt_intent_norm_batch,
            flight_batch,
            tcrs_relevance_gate_batch,
            tcrs_waist_authority_gate_batch,
            a_sonic_hist_batch,
            next_proprio_batch,
            next_contact_batch,
            next_foot_patch_batch,
            dynamics_valid_batch,
            path_state_batch,
            temporal_mean_batch,
        ) in generator:
            num_aug = 1
            original_batch_size = obs_batch.shape[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                        advantages_batch.std() + 1e-8
                    )

            if self.symmetry and self.symmetry["use_data_augmentation"]:
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                    obs_type="policy",
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch,
                    actions=None,
                    env=self.symmetry["_env"],
                    obs_type="critic",
                )
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(
                    num_aug, 1
                )
                # Handle (B, *) and recurrent (T, N, *) / multi-head (…, 2).
                expand = (num_aug,) + (1,) * (target_values_batch.ndim - 1)
                target_values_batch = target_values_batch.repeat(*expand)
                expand_adv = (num_aug,) + (1,) * (advantages_batch.ndim - 1)
                advantages_batch = advantages_batch.repeat(*expand_adv)
                expand_ret = (num_aug,) + (1,) * (returns_batch.ndim - 1)
                returns_batch = returns_batch.repeat(*expand_ret)
                flat_mask_batch = flat_mask_batch.repeat(num_aug, 1)
                delta_h_prev_batch = delta_h_prev_batch.repeat(
                    num_aug, *([1] * (delta_h_prev_batch.ndim - 1))
                )
                delta_h_prev2_batch = delta_h_prev2_batch.repeat(
                    num_aug, *([1] * (delta_h_prev2_batch.ndim - 1))
                )
                valid_vel_batch = valid_vel_batch.repeat(num_aug, 1)
                valid_acc_batch = valid_acc_batch.repeat(num_aug, 1)
                if tcrs_relevance_gate_batch is not None:
                    tcrs_relevance_gate_batch = tcrs_relevance_gate_batch.repeat(
                        num_aug, 1
                    )
                if tcrs_waist_authority_gate_batch is not None:
                    tcrs_waist_authority_gate_batch = (
                        tcrs_waist_authority_gate_batch.repeat(num_aug, 1)
                    )

            self.policy.act(
                obs_batch,
                masks=masks_batch,
                hidden_states=hid_states_batch[0],
                a_sonic_hist=a_sonic_hist_batch,
                update_a_sonic_hist=False,
            )
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self._evaluate_for_update(
                critic_obs_batch, masks_batch, hid_states_batch[1]
            )
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl_mu_dim = torch.square(old_mu_batch - mu_batch) / (
                        2.0 * torch.square(sigma_batch)
                    )
                    kl_sigma_dim = (
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + torch.square(old_sigma_batch)
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5
                    )
                    kl_dim = kl_mu_dim + kl_sigma_dim
                    kl = torch.sum(kl_dim, axis=-1)
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(
                            kl_mean, op=torch.distributed.ReduceOp.SUM
                        )
                        kl_mean /= self.gpu_world_size
                    kl_mean_value = float(kl_mean.item())
                    minibatch_kl_means.append(kl_mean_value)
                    adaptive_lr_down_triggers += int(
                        kl_mean_value > self.desired_kl * 2.0
                    )
                    adaptive_lr_up_triggers += int(
                        0.0 < kl_mean_value < self.desired_kl / 2.0
                    )
                    # Match rsl_rl PPO / SONIC TRL: adapt actor LR every minibatch.
                    self._adapt_actor_learning_rate_from_kl(kl_mean)
                    kl_sum += kl_mean_value
                    kl_count += 1
                    if pre_update_kl is None:
                        pre_update_kl = float(kl_mean.item())
                    kl_samples.append(kl.detach().reshape(-1).float().cpu())
                    kl_mu_sum += float(kl_mu_dim.sum(dim=-1).mean().item())
                    kl_sigma_sum += float(kl_sigma_dim.sum(dim=-1).mean().item())
                    dim_mean = (
                        kl_dim.reshape(-1, kl_dim.shape[-1])
                        .mean(dim=0)
                        .detach()
                        .float()
                        .cpu()
                    )
                    kl_dim_sum = (
                        dim_mean if kl_dim_sum is None else kl_dim_sum + dim_mean
                    )
                    kl_dim_count += 1
                    epoch = min(
                        update_count // self.num_mini_batches,
                        self.num_learning_epochs - 1,
                    )
                    kl_epoch_sum[epoch] += float(kl_mean.item())
                    kl_epoch_count[epoch] += 1

            ratio = torch.exp(
                actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            )
            clip_fraction_sum += float(
                ((ratio < 1.0 - self.clip_param) | (ratio > 1.0 + self.clip_param))
                .float()
                .mean()
                .item()
            )
            if (
                not group_grad_stats
                and self.gradient_diag_interval > 0
                and self._teacher_update_count % self.gradient_diag_interval == 0
            ):
                group_grad_stats = self._group_policy_gradient_diagnostics(
                    ratio, group_advantages_batch
                )
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_per_sample = torch.max(surrogate, surrogate_clipped)
            surrogate_loss = surrogate_per_sample.mean()

            # Per-joint optimizer diagnostics.  The policy currently uses a
            # direct std parameter, so its gradient is projected to log-std
            # coordinates (dL/dlogσ = σ·dL/dσ).  This makes the series directly
            # comparable if a future run uses native ``noise_std_type=log``.
            std_param = getattr(
                self.policy,
                "std"
                if getattr(self.policy, "noise_std_type", "scalar") == "scalar"
                else "log_std",
                None,
            )
            if torch.is_tensor(std_param) and std_param.requires_grad:
                surrogate_std_grad = torch.autograd.grad(
                    surrogate_loss, std_param, retain_graph=True, allow_unused=True
                )[0]
                if surrogate_std_grad is None:
                    surrogate_std_grad = torch.zeros_like(std_param)
                sigma_flat = (
                    sigma_batch.detach().float().reshape(-1, sigma_batch.shape[-1])
                )
                delta_mu_flat = (
                    (mu_batch.detach() - old_mu_batch.detach())
                    .float()
                    .reshape(-1, mu_batch.shape[-1])
                )
                std_vector = sigma_flat.mean(dim=0)
                if getattr(self.policy, "noise_std_type", "scalar") == "scalar":
                    surrogate_logstd_grad = (
                        surrogate_std_grad.detach().float() * std_vector
                    )
                else:
                    surrogate_logstd_grad = surrogate_std_grad.detach().float()
                entropy_logstd_grad = torch.full_like(
                    surrogate_logstd_grad, -float(self.entropy_coef)
                )
                delta_mu_abs = delta_mu_flat.abs().mean(dim=0)
                delta_mu_over_std = (
                    delta_mu_flat.abs() / sigma_flat.clamp_min(1.0e-8)
                ).mean(dim=0)
                std_sum = std_vector if std_sum is None else std_sum + std_vector
                delta_mu_abs_sum = (
                    delta_mu_abs
                    if delta_mu_abs_sum is None
                    else delta_mu_abs_sum + delta_mu_abs
                )
                delta_mu_over_std_sum = (
                    delta_mu_over_std
                    if delta_mu_over_std_sum is None
                    else delta_mu_over_std_sum + delta_mu_over_std
                )
                surrogate_logstd_grad_sum = (
                    surrogate_logstd_grad
                    if surrogate_logstd_grad_sum is None
                    else surrogate_logstd_grad_sum + surrogate_logstd_grad
                )
                entropy_logstd_grad_sum = (
                    entropy_logstd_grad
                    if entropy_logstd_grad_sum is None
                    else entropy_logstd_grad_sum + entropy_logstd_grad
                )

                # One real minibatch every ``gradient_diag_interval`` is enough
                # to identify which state marginals request global σ contraction.
                # Conditional gradients are sample-weighted only within this
                # minibatch; they are diagnostics, never optimizer inputs.
                do_bucket_diag = (
                    self.gradient_diag_interval > 0
                    and self._teacher_update_count % self.gradient_diag_interval == 0
                    and not conditional_logstd_grad
                )
                if do_bucket_diag:
                    direct_std = (
                        getattr(self.policy, "noise_std_type", "scalar") == "scalar"
                    )
                    bucket_masks: dict[str, torch.Tensor] = {}
                    if adapt_intent_norm_batch is not None:
                        demand = adapt_intent_norm_batch.reshape(-1)
                        bucket_masks["adapt_intent_low"] = demand <= 0.02
                        bucket_masks["adapt_intent_high"] = demand >= 0.10
                    if flight_batch is not None:
                        flight_flat = flight_batch.reshape(-1).to(dtype=torch.bool)
                        bucket_masks["flight"] = flight_flat
                        bucket_masks["stance"] = ~flight_flat
                    if terrain_levels_batch is not None:
                        levels_flat = terrain_levels_batch.reshape(-1).long()
                        for level in torch.unique(
                            levels_flat[levels_flat >= 0]
                        ).tolist():
                            bucket_masks[f"terrain_L{int(level)}"] = levels_flat == int(
                                level
                            )
                    for name, mask in bucket_masks.items():
                        gradient = self._masked_logstd_surrogate_gradient(
                            surrogate_per_sample,
                            mask,
                            std_param,
                            std_vector,
                            direct_std=direct_std,
                        )
                        if gradient is None:
                            continue
                        conditional_logstd_grad[name] = gradient.mean()
                        conditional_logstd_weight[name] = int(mask.sum().item())
                # ``kl_mu_dim`` is formed in the adaptive-KL block above.  Its
                # exact same denominator (current σ) is reported per joint.
                if self.desired_kl is not None and self.schedule == "adaptive":
                    kl_mu_mean = (
                        kl_mu_dim.detach()
                        .float()
                        .reshape(-1, kl_mu_dim.shape[-1])
                        .mean(dim=0)
                    )
                    kl_mu_dim_sum = (
                        kl_mu_mean
                        if kl_mu_dim_sum is None
                        else kl_mu_dim_sum + kl_mu_mean
                    )
                per_joint_count += 1

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (
                    value_batch - target_values_batch
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
            )

            # Apply rollout relevance to the current actor mean only.
            tcrs_mean_identity_loss = None
            if (
                tcrs_relevance_gate_batch is not None
                and self.tcrs_mean_identity_off_coef > 0.0
                and mu_batch.shape[-1] > 0
            ):
                gate = _flatten_time_env(
                    tcrs_relevance_gate_batch[:original_batch_size]
                ).clamp(0.0, 1.0)
                mean_flat = _flatten_time_env(mu_batch)
                if gate.shape != (mean_flat.shape[0], 2):
                    raise RuntimeError(
                        "TCRS mean identity rollout gate does not align with actor mean: "
                        f"gate={tuple(gate.shape)}, mean={tuple(mean_flat.shape)}"
                    )
                names = tuple(
                    getattr(self.policy, "delta_a_active_joint_names", ()) or ()
                )
                if len(names) != int(mean_flat.shape[-1]):
                    raise RuntimeError(
                        "TCRS mean identity requires active delta-a joint names matching policy dimension; "
                        f"got {len(names)} names for {mean_flat.shape[-1]} dims."
                    )
                # Identity only on left_/right_ leg dims. Extra active joints
                # (e.g. waist in legs_waist) are intentionally excluded so
                # torso residuals stay free of the foot-relevance L2 gate.
                left_idx = [
                    i
                    for i, name in enumerate(names)
                    if str(name).lower().startswith("left_")
                ]
                right_idx = [
                    i
                    for i, name in enumerate(names)
                    if str(name).lower().startswith("right_")
                ]
                if not left_idx or not right_idx:
                    raise RuntimeError(
                        "TCRS mean identity needs left_/right_ residual dims; "
                        f"got active joints {names}."
                    )
                lam = (
                    self.tcrs_mean_identity_off_coef * (1.0 - gate)
                    + self.tcrs_mean_identity_on_coef * gate
                )
                left_l2 = mean_flat[:, left_idx].square().mean(dim=-1)
                right_l2 = mean_flat[:, right_idx].square().mean(dim=-1)
                tcrs_mean_identity_loss = (
                    0.5 * (lam[:, 0] * left_l2 + lam[:, 1] * right_l2).mean()
                )
                loss = loss + tcrs_mean_identity_loss
                tcrs_mean_identity_gate_sum += float(gate.mean().detach().item())
                tcrs_mean_identity_lambda_sum += float(lam.mean().detach().item())

            tcrs_waist_mean_identity_loss = None
            if (
                tcrs_waist_authority_gate_batch is not None
                and self.tcrs_waist_mean_identity_off_coef > 0.0
                and mu_batch.shape[-1] > 0
            ):
                waist_gate = _flatten_time_env(
                    tcrs_waist_authority_gate_batch[:original_batch_size]
                ).clamp(0.0, 1.0)
                mean_flat = _flatten_time_env(mu_batch)
                names = tuple(
                    getattr(self.policy, "delta_a_active_joint_names", ()) or ()
                )
                waist_idx = [
                    i
                    for i, name in enumerate(names)
                    if "waist_roll" in str(name) or "waist_pitch" in str(name)
                ]
                if len(waist_idx) != 2:
                    raise RuntimeError(
                        "TCRS waist mean identity expects waist_roll and waist_pitch "
                        f"in active joints; got {names}."
                    )
                if waist_gate.shape != (mean_flat.shape[0], 1):
                    raise RuntimeError(
                        "TCRS waist authority gate does not align with actor mean: "
                        f"gate={tuple(waist_gate.shape)}, mean={tuple(mean_flat.shape)}"
                    )
                lam_w = (
                    self.tcrs_waist_mean_identity_off_coef * (1.0 - waist_gate)
                    + self.tcrs_waist_mean_identity_on_coef * waist_gate
                )
                waist_l2 = mean_flat[:, waist_idx].square().mean(dim=-1)
                tcrs_waist_mean_identity_loss = (
                    0.5 * (lam_w.squeeze(-1) * waist_l2).mean()
                )
                loss = loss + tcrs_waist_mean_identity_loss
                tcrs_waist_authority_gate_sum += float(
                    waist_gate.mean().detach().item()
                )
                tcrs_waist_identity_lambda_sum += float(lam_w.mean().detach().item())

            # Doc §14 residual constraints (use original batch slice if symmetry-augmented).
            last = self.policy.get_last_forward_output()
            if last is not None and "delta_h" in last:
                delta_h = _flatten_time_env(last["delta_h"][:original_batch_size])
                targets = {
                    "flat_mask": _flatten_time_env(
                        flat_mask_batch[:original_batch_size]
                    ),
                    "delta_h_prev": _flatten_time_env(
                        delta_h_prev_batch[:original_batch_size]
                    ),
                    "delta_h_prev2": _flatten_time_env(
                        delta_h_prev2_batch[:original_batch_size]
                    ),
                    "valid_vel": _flatten_time_env(
                        valid_vel_batch[:original_batch_size]
                    ),
                    "valid_acc": _flatten_time_env(
                        valid_acc_batch[:original_batch_size]
                    ),
                }
                aux_losses = self.loss_registry.compute({"delta_h": delta_h}, targets)
                loss = loss + self.loss_registry.weighted_sum(aux_losses)
                for name, value in aux_losses.items():
                    mean_aux[name] += value.item()
                mean_residual_l2 += delta_h.detach().pow(2).mean().item()
                if "h_ref" in last and "z_adapt" in last:
                    with torch.no_grad():
                        z_ref = self.policy.actor_module.sonic.quantize(
                            last["h_ref"][:original_batch_size]
                        )
                        mean_token_change += token_change_rate(
                            z_ref, last["z_adapt"][:original_batch_size]
                        ).item()

            correction_recon_loss = None
            if (
                self.correction_recon_coef > 0.0
                and last is not None
                and "correction_pred" in last
                and "correction_target" in last
            ):
                from rsl_rl.modules.perceptive_sonic_teacher.correction_descriptor import (
                    correction_descriptor_huber_loss,
                )

                pred = _flatten_time_env(last["correction_pred"][:original_batch_size])
                tgt = _flatten_time_env(last["correction_target"][:original_batch_size])
                correction_recon_loss = correction_descriptor_huber_loss(
                    pred, tgt, delta=self.correction_huber_delta
                )
                loss = loss + self.correction_recon_coef * correction_recon_loss
                mean_correction_recon += float(correction_recon_loss.detach().item())
                z_norm = last.get("z_intent_norm")
                if torch.is_tensor(z_norm):
                    mean_z_intent_norm += float(z_norm.detach().item())
                elif "z_intent" in last:
                    mean_z_intent_norm += float(
                        last["z_intent"][:original_batch_size]
                        .detach()
                        .norm(dim=-1)
                        .mean()
                        .item()
                    )
                correction_update_count += 1

            if self._enable_dynamics_pred and last is not None:
                from rsl_rl.modules.perceptive_sonic_teacher.dynamics_prediction import (
                    contact_bce_loss,
                    foot_patch_prediction_mse,
                    proprio_prediction_mse,
                )

                valid = (
                    None
                    if dynamics_valid_batch is None
                    else _flatten_time_env(dynamics_valid_batch[:original_batch_size])
                )
                if (
                    self.dynamics_pred_proprio_coef > 0.0
                    and "pred_proprio" in last
                    and next_proprio_batch is not None
                ):
                    pred_p = _flatten_time_env(
                        last["pred_proprio"][:original_batch_size]
                    )
                    tgt_p = _flatten_time_env(next_proprio_batch[:original_batch_size])
                    l_p = proprio_prediction_mse(pred_p, tgt_p, valid=valid)
                    loss = loss + self.dynamics_pred_proprio_coef * l_p
                    mean_aux["dynamics_pred_proprio"] = mean_aux.get(
                        "dynamics_pred_proprio", 0.0
                    ) + float(l_p.detach().item())
                if (
                    self.dynamics_pred_contact_coef > 0.0
                    and "pred_contact_logits" in last
                    and next_contact_batch is not None
                ):
                    pred_c = _flatten_time_env(
                        last["pred_contact_logits"][:original_batch_size]
                    )
                    tgt_c = _flatten_time_env(next_contact_batch[:original_batch_size])
                    l_c = contact_bce_loss(pred_c, tgt_c, valid=valid)
                    loss = loss + self.dynamics_pred_contact_coef * l_c
                    mean_aux["dynamics_pred_contact"] = mean_aux.get(
                        "dynamics_pred_contact", 0.0
                    ) + float(l_c.detach().item())
                if (
                    self.dynamics_pred_foot_patch_coef > 0.0
                    and "pred_foot_patch" in last
                    and next_foot_patch_batch is not None
                ):
                    pred_f = _flatten_time_env(
                        last["pred_foot_patch"][:original_batch_size]
                    )
                    tgt_f = _flatten_time_env(
                        next_foot_patch_batch[:original_batch_size]
                    )
                    l_f = foot_patch_prediction_mse(pred_f, tgt_f, valid=valid)
                    loss = loss + self.dynamics_pred_foot_patch_coef * l_f
                    mean_aux["dynamics_pred_foot_patch"] = mean_aux.get(
                        "dynamics_pred_foot_patch", 0.0
                    ) + float(l_f.detach().item())
                z_q_norm = last.get("z_q_norm")
                if torch.is_tensor(z_q_norm):
                    mean_aux["fsq_z_q_norm"] = mean_aux.get(
                        "fsq_z_q_norm", 0.0
                    ) + float(z_q_norm.detach().item())

            if (
                self.foot_patch_recon_coef > 0.0
                and last is not None
                and "foot_patch_recon_pred" in last
            ):
                from rsl_rl.modules.perceptive_sonic_teacher.dynamics_prediction import (
                    foot_patch_prediction_mse,
                )

                target = last.get("input_data", {}).get("foot_scans")
                if target is None:
                    raise RuntimeError(
                        "foot_patch_recon requires the privileged 'foot_scans' observation group."
                    )
                pred_patch = _flatten_time_env(
                    last["foot_patch_recon_pred"][:original_batch_size]
                )
                patch_dim = int(pred_patch.shape[-2] * pred_patch.shape[-1])
                pred_patch = pred_patch.reshape(-1, patch_dim)
                target_patch = (
                    _flatten_time_env(target[:original_batch_size])
                    .reshape(pred_patch.shape[0], -1)
                    .detach()
                )
                patch_loss = foot_patch_prediction_mse(pred_patch, target_patch)
                loss = loss + self.foot_patch_recon_coef * patch_loss
                mean_aux["foot_patch_recon"] = mean_aux.get(
                    "foot_patch_recon", 0.0
                ) + float(patch_loss.detach().item())

            prediction_losses = {}
            if self.action_conditioned_prediction:
                if (
                    last is None
                    or path_state_batch is None
                    or len(path_state_batch) != 3
                ):
                    raise RuntimeError(
                        "Missing recorded CURRENT execution condition in PPO minibatch"
                    )
                adaptor = self.policy.actor_module.adaptor
                unified = adaptor.action_conditioned_predictor(
                    adaptor.last_pre_trunk[:original_batch_size], path_state_batch[2]
                )
                last["foot_path_height_pred"] = unified["path_height"].reshape(-1, 2, 4)
                last["next_state_pred"] = unified
            if self.foot_path_height_coef > 0.0:
                from rsl_rl.modules.perceptive_sonic_teacher.path_height_prediction import (
                    path_height_prediction_loss,
                )

                if last is None or "foot_path_height_pred" not in last:
                    raise RuntimeError(
                        "Path-height loss enabled without the future-path decoder"
                    )
                target = last.get("input_data", {}).get("foot_scans")
                if target is None:
                    raise RuntimeError(
                        "Missing privileged future-path height/validity labels"
                    )
                # Forward outputs already have a flattened sample axis. The
                # second axis is feet, NOT time/environment.
                pred = last["foot_path_height_pred"][:original_batch_size]
                packed = target[:original_batch_size].reshape(pred.shape[0], -1)[:, :16]
                path_loss, path_stats = path_height_prediction_loss(pred, packed)
                loss = loss + self.foot_path_height_coef * path_loss
                prediction_losses["path"] = self.foot_path_height_coef * path_loss
                for name, value in {
                    "foot_path_height": path_loss,
                    **path_stats,
                }.items():
                    mean_aux[name] = mean_aux.get(name, 0.0) + float(
                        value.detach().item()
                    )

            if self._enable_path_state_pred:
                from rsl_rl.modules.perceptive_sonic_teacher.path_state_prediction import (
                    path_state_prediction_loss,
                )

                if (
                    last is None
                    or "next_state_pred" not in last
                    or path_state_batch is None
                ):
                    raise RuntimeError(
                        "Next-state losses enabled without predictions/transition labels"
                    )
                following, transition_valid = path_state_batch[:2]
                current = last["input_data"]["foot_scans"][:original_batch_size]
                predictions = {
                    k: v[:original_batch_size]
                    for k, v in last["next_state_pred"].items()
                }
                state_losses, state_stats = path_state_prediction_loss(
                    predictions,
                    following,
                    current,
                    transition_valid,
                    contact_transition_weight=self.next_contact_transition_weight,
                )
                for name, value in state_losses.items():
                    loss = loss + self.next_state_coefs[name] * value
                    if self.next_state_coefs[name] > 0:
                        prediction_losses[name] = self.next_state_coefs[name] * value
                    mean_aux[f"next_{name}"] = mean_aux.get(
                        f"next_{name}", 0.0
                    ) + float(value.detach())
                for name, value in state_stats.items():
                    mean_aux[name] = mean_aux.get(name, 0.0) + float(value)
                if self.action_conditioned_prediction:
                    from rsl_rl.modules.perceptive_sonic_teacher.action_conditioned_prediction import (
                        physical_delta_loss,
                    )

                    delta_losses, delta_stats = physical_delta_loss(
                        predictions,
                        current,
                        following,
                        transition_valid,
                        **self.physical_delta_scales,
                    )
                    for name, value in delta_losses.items():
                        coef = self.physical_delta_coefs[name]
                        loss = loss + coef * value
                        if coef > 0:
                            prediction_losses[name] = coef * value
                        mean_aux[f"next_{name}"] = mean_aux.get(
                            f"next_{name}", 0.0
                        ) + float(value.detach())
                    for name, value in delta_stats.items():
                        mean_aux[name] = mean_aux.get(name, 0.0) + float(value)

            if self.proprio_velocity_coef > 0.0:
                from rsl_rl.modules.perceptive_sonic_teacher.velocity_prediction import (
                    proprio_velocity_prediction_loss,
                )

                if last is None or "proprio_velocity_pred" not in last:
                    raise RuntimeError(
                        "Velocity loss enabled without the proprio velocity decoder"
                    )
                target = last.get("input_data", {}).get("proprio_velocity_target")
                if target is None:
                    raise RuntimeError("Missing privileged body-frame velocity labels")
                velocity_loss, velocity_stats = proprio_velocity_prediction_loss(
                    last["proprio_velocity_pred"][:original_batch_size],
                    target[:original_batch_size],
                )
                loss = loss + self.proprio_velocity_coef * velocity_loss
                prediction_losses["velocity"] = (
                    self.proprio_velocity_coef * velocity_loss
                )
                for name, value in {
                    "proprio_velocity": velocity_loss,
                    **velocity_stats,
                }.items():
                    mean_aux[name] = mean_aux.get(name, 0.0) + float(
                        value.detach().item()
                    )

            if (
                prediction_losses
                and update_count == 0
                and self.gradient_diag_interval > 0
                and self._teacher_update_count % self.gradient_diag_interval == 0
            ):
                from .mean_smoothing import gradient_comparison

                actor_module = self.policy.actor_module
                adaptor = actor_module.adaptor
                # Compare on SHARED parameters, not auxiliary-only head weights.
                # Rank-local, first minibatch, before all-reduce/grad clipping.
                blocks = {
                    "perception": list(actor_module.perceptive_encoder.parameters()),
                    "projections": [
                        p
                        for name, p in adaptor.named_parameters()
                        if name.startswith(
                            (
                                "h_proj.",
                                "a_proj.",
                                "proprio_proj.",
                                "ctx_up.",
                                "foot_query_encoder.",
                                "foot_token_attn.",
                                "foot_ctx_gate.",
                                "foot_attn_norm.",
                                "foot_side_embed",
                            )
                        )
                    ],
                }
                for task, weighted_loss in prediction_losses.items():
                    for block, params in blocks.items():
                        if params:
                            probe = gradient_comparison(
                                weighted_loss, surrogate_loss, params
                            )
                            group_grad_stats.update(
                                {
                                    key.replace(
                                        "mean_smoothing", f"prediction_{task}_{block}"
                                    ): value
                                    for key, value in probe.items()
                                }
                            )

            if self.mean_smoothing_enabled:
                from .mean_smoothing import (
                    composed_mean,
                    gradient_comparison,
                    mean_smoothing_loss,
                )

                if temporal_mean_batch is None or last is None:
                    raise RuntimeError(
                        "Mean smoothing enabled without adjacent rollout pairs"
                    )
                prev_obs, pair_valid, low_ref_gate = temporal_mean_batch
                previous = self.policy.temporal_mean_forward(prev_obs)
                smooth_loss, smooth_stats = mean_smoothing_loss(
                    last["action_mean"],
                    previous["action_mean"],
                    composed_mean(self.policy.actor_module, last),
                    composed_mean(self.policy.actor_module, previous),
                    pair_valid,
                    low_ref_gate,
                    self.mean_smoothing_residual_coef,
                    self.mean_smoothing_command_coef,
                )
                if (
                    update_count == 0
                    and self.gradient_diag_interval > 0
                    and self._teacher_update_count % self.gradient_diag_interval == 0
                ):
                    group_grad_stats.update(
                        gradient_comparison(
                            smooth_loss,
                            surrogate_loss,
                            list(
                                self.policy.actor_module.perceptive_encoder.parameters()
                            )
                            + list(self.policy.actor_module.adaptor.parameters()),
                        )
                    )
                loss = loss + smooth_loss
                for name, value in smooth_stats.items():
                    mean_aux[name] = mean_aux.get(name, 0.0) + float(
                        value.detach().item()
                    )

            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch,
                        actions=None,
                        env=self.symmetry["_env"],
                        obs_type="policy",
                    )
                    num_aug = int(obs_batch.shape[0] / original_batch_size)
                mean_actions_batch = self.policy.act_inference(
                    obs_batch.detach().clone()
                )
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None,
                    actions=action_mean_orig,
                    env=self.symmetry["_env"],
                    obs_type="policy",
                )
                mse_loss = nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:],
                    actions_mean_symm_batch.detach()[original_batch_size:],
                )
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            if self.rnd:
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                rnd_loss = nn.MSELoss()(predicted_embedding, target_embedding)

            if callable(getattr(self, "sequence_auxiliary_loss", None)):
                sequence_loss, sequence_stats = self.sequence_auxiliary_loss(loss)
                loss = loss + sequence_loss
                for name, value in sequence_stats.items():
                    mean_aux[name] = mean_aux.get(name, 0.0) + float(value)

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            actor_norm_sq = 0.0
            decoder_norm_sq = 0.0
            ppo_norm_sq = 0.0
            decoder = getattr(
                getattr(getattr(self.policy, "actor_module", None), "adaptor", None),
                "correction_decoder",
                None,
            )
            decoder_param_ids = (
                {id(p) for p in decoder.parameters()} if decoder is not None else set()
            )
            for param in self._iter_actor_parameters():
                if param.grad is not None:
                    gsq = float(param.grad.detach().float().square().sum().item())
                    actor_norm_sq += gsq
                    if id(param) in decoder_param_ids:
                        decoder_norm_sq += gsq
                    else:
                        ppo_norm_sq += gsq
            actor_grad_norm_sum += actor_norm_sq**0.5
            decoder_grad_norm_sum += decoder_norm_sq**0.5
            ppo_actor_grad_norm_sum += ppo_norm_sq**0.5
            std_param = getattr(
                self.policy,
                "std"
                if getattr(self.policy, "noise_std_type", "scalar") == "scalar"
                else "log_std",
                None,
            )
            if torch.is_tensor(std_param) and std_param.grad is not None:
                std_grad_norm_sum += float(
                    std_param.grad.detach().float().norm().item()
                )

            nn.utils.clip_grad_norm_(
                list(self._iter_trainable_parameters()), self.max_grad_norm
            )
            self.optimizer.step()
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            if tcrs_mean_identity_loss is not None:
                mean_tcrs_mean_identity += tcrs_mean_identity_loss.item()
            if tcrs_waist_mean_identity_loss is not None:
                mean_tcrs_waist_mean_identity += tcrs_waist_mean_identity_loss.item()
            update_count += 1
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        mean_kl = (kl_sum / kl_count) if kl_count > 0 else None

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        for name in mean_aux:
            mean_aux[name] /= num_updates
        mean_token_change /= num_updates
        mean_residual_l2 /= num_updates
        mean_tcrs_mean_identity /= num_updates
        mean_tcrs_waist_mean_identity /= num_updates

        self.storage.clear()

        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "residual_l2": mean_residual_l2,
            "token_change_rate": mean_token_change,
            "tcrs_mean_identity": mean_tcrs_mean_identity,
            "tcrs_waist_mean_identity": mean_tcrs_waist_mean_identity,
            **mean_aux,
        }
        if mean_kl is not None:
            loss_dict["kl"] = mean_kl
            all_kl = torch.cat(kl_samples) if kl_samples else torch.empty(0)
            if all_kl.numel() > 0:
                loss_dict["kl_p50"] = float(torch.quantile(all_kl, 0.50).item())
                loss_dict["kl_p90"] = float(torch.quantile(all_kl, 0.90).item())
                loss_dict["kl_max"] = float(all_kl.max().item())
            loss_dict["kl_pre_update"] = float(pre_update_kl or 0.0)
            loss_dict["kl_mu"] = kl_mu_sum / max(kl_count, 1)
            loss_dict["kl_sigma"] = kl_sigma_sum / max(kl_count, 1)
            loss_dict["kl_epoch_first"] = kl_epoch_sum[0] / max(kl_epoch_count[0], 1)
            loss_dict["kl_epoch_last"] = kl_epoch_sum[-1] / max(kl_epoch_count[-1], 1)
            if kl_dim_sum is not None and kl_dim_count > 0:
                dim_mean = kl_dim_sum / kl_dim_count
                top_values, top_indices = torch.topk(
                    dim_mean, k=min(3, dim_mean.numel())
                )
                loss_dict["kl_top1_value"] = float(top_values[0].item())
                loss_dict["kl_top1_dim"] = float(top_indices[0].item())
                loss_dict["kl_top3_share"] = float(
                    top_values.sum().div(dim_mean.sum().clamp_min(1.0e-12)).item()
                )
        loss_dict["clip_fraction"] = clip_fraction_sum / max(update_count, 1)
        loss_dict["actor_grad_norm"] = actor_grad_norm_sum / max(update_count, 1)
        loss_dict["std_grad_norm"] = std_grad_norm_sum / max(update_count, 1)
        if correction_update_count > 0:
            loss_dict["Intent/recon_loss"] = (
                mean_correction_recon / correction_update_count
            )
            loss_dict["Intent/z_norm"] = mean_z_intent_norm / correction_update_count
            loss_dict["Intent/decoder_grad_norm"] = decoder_grad_norm_sum / max(
                update_count, 1
            )
            loss_dict["Intent/ppo_grad_norm"] = ppo_actor_grad_norm_sum / max(
                update_count, 1
            )
        if self._z_temporal_count > 0:
            loss_dict["Intent/z_temporal_delta"] = (
                self._z_temporal_sum / self._z_temporal_count
            )
            self._z_temporal_sum = 0.0
            self._z_temporal_count = 0.0
        std = getattr(
            self.policy,
            "std"
            if getattr(self.policy, "noise_std_type", "scalar") == "scalar"
            else "log_std",
            None,
        )
        if torch.is_tensor(std) and hasattr(self.policy, "_min_noise_std"):
            effective = (
                std.detach().exp()
                if getattr(self.policy, "noise_std_type", "scalar") == "log"
                else std.detach()
            )
            floor = self.policy._min_noise_std.detach()
            loss_dict["std_at_floor_count"] = float(
                (effective <= floor * 1.01).sum().item()
            )
        loss_dict.update(group_grad_stats)
        optimization_diagnostics: dict[str, torch.Tensor | float] = dict(
            rollout_value_stats
        )
        if self.tcrs_mean_identity_off_coef > 0.0:
            optimization_diagnostics["tcrs_mean_identity_gate"] = (
                tcrs_mean_identity_gate_sum / max(update_count, 1)
            )
            optimization_diagnostics["tcrs_mean_identity_lambda"] = (
                tcrs_mean_identity_lambda_sum / max(update_count, 1)
            )
        if self.tcrs_waist_mean_identity_off_coef > 0.0:
            optimization_diagnostics["tcrs_waist_authority_gate"] = (
                tcrs_waist_authority_gate_sum / max(update_count, 1)
            )
            optimization_diagnostics["tcrs_waist_identity_lambda"] = (
                tcrs_waist_identity_lambda_sum / max(update_count, 1)
            )
        if minibatch_kl_means:
            num_minibatches = len(minibatch_kl_means)
            optimization_diagnostics["minibatch_kl_mean"] = float(
                sum(minibatch_kl_means) / num_minibatches
            )
            optimization_diagnostics["minibatch_kl_max"] = float(
                max(minibatch_kl_means)
            )
            optimization_diagnostics["minibatch_kl_gt_0p02_fraction"] = float(
                adaptive_lr_down_triggers / num_minibatches
            )
            optimization_diagnostics["minibatch_kl_lt_0p005_fraction"] = float(
                adaptive_lr_up_triggers / num_minibatches
            )
            # Aliases state the exact scheduler event rather than asking the
            # reader to infer it from a sample-wise KL quantile.
            optimization_diagnostics["down_trigger_fraction"] = float(
                adaptive_lr_down_triggers / num_minibatches
            )
            optimization_diagnostics["up_trigger_fraction"] = float(
                adaptive_lr_up_triggers / num_minibatches
            )
        if per_joint_count > 0:
            denom = float(per_joint_count)
            if std_sum is not None:
                optimization_diagnostics["std_per_joint"] = std_sum / denom
            if delta_mu_abs_sum is not None:
                optimization_diagnostics["delta_mu_abs_per_joint"] = (
                    delta_mu_abs_sum / denom
                )
            if delta_mu_over_std_sum is not None:
                optimization_diagnostics["delta_mu_over_std_per_joint"] = (
                    delta_mu_over_std_sum / denom
                )
            if kl_mu_dim_sum is not None:
                optimization_diagnostics["kl_mu_per_joint"] = kl_mu_dim_sum / denom
            if surrogate_logstd_grad_sum is not None:
                optimization_diagnostics["logstd_grad_surrogate_per_joint"] = (
                    surrogate_logstd_grad_sum / denom
                )
            if entropy_logstd_grad_sum is not None:
                optimization_diagnostics["logstd_grad_entropy_per_joint"] = (
                    entropy_logstd_grad_sum / denom
                )
        for name, gradient in conditional_logstd_grad.items():
            optimization_diagnostics[f"conditional_logstd_grad/{name}"] = float(
                gradient.item()
            )
            optimization_diagnostics[f"conditional_sample_count/{name}"] = float(
                conditional_logstd_weight[name]
            )
        at_floor = float(self.learning_rate <= self.adaptive_lr_min * (1.0 + 1.0e-8))
        self._lr_floor_history.append(at_floor)
        history = list(self._lr_floor_history)
        for window in (100, 500):
            if history:
                optimization_diagnostics[f"lr_floor_fraction_{window}"] = float(
                    sum(history[-window:]) / min(len(history), window)
                )
        # Preserve keys written earlier this iteration (e.g. after GAE).
        prev = self._last_optimization_diagnostics
        if isinstance(prev, dict):
            for key in ("tcrs_train_exclude_fraction",):
                if key in prev and key not in optimization_diagnostics:
                    optimization_diagnostics[key] = prev[key]
        self._last_optimization_diagnostics = optimization_diagnostics
        self._rollout_terrain_levels = None
        self._rollout_adapt_intent_norm = None
        self._rollout_flight = None
        self._rollout_tcrs_relevance_gate = None
        self._rollout_tcrs_waist_authority_gate = None
        self._rollout_tcrs_train_include = None
        self._raw_advantages = None
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        self._teacher_update_count += 1
        return loss_dict

    def reduce_parameters(self):
        """All-reduce gradients over trainable Teacher parameters only."""
        grads = [
            param.grad.view(-1)
            for param in self._iter_trainable_parameters()
            if param.grad is not None
        ]
        if self.rnd:
            grads += [
                param.grad.view(-1)
                for param in self.rnd.parameters()
                if param.grad is not None
            ]
        if not grads:
            return
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        offset = 0
        params = list(self._iter_trainable_parameters())
        if self.rnd:
            params = list(chain(params, self.rnd.parameters()))
        for param in params:
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(
                    all_grads[offset : offset + numel].view_as(param.grad.data)
                )
                offset += numel
