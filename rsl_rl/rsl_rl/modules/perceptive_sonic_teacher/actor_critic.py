# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""RSL-RL policy wrapper for Perceptive SONIC Teacher (residual action space)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.modules.perceptive_sonic_teacher.critic import PerceptiveSonicTeacherCritic
from rsl_rl.modules.perceptive_sonic_teacher.teacher_module import (
    PerceptiveSonicTeacherModule,
)
from rsl_rl.modules.perceptive_sonic_teacher.utils import (
    assemble_perceptive_obs_dict,
    unflatten_perceptive_obs,
)
from rsl_rl.modules.sonic.utils import to_config
from rsl_rl.utils import unpad_trajectories


def unpad_recurrent_values(
    values: torch.Tensor, masks: torch.Tensor | None
) -> torch.Tensor:
    """Map padded trajectory values ``(T, n_traj, ...)`` back to ``(T, n_envs, ...)``.

    Official recurrent PPO stores advantages / actions in env-sliced layout.
    ``Memory`` already unpads the GRU; the feedforward critic must do the same.
    """
    if masks is None or values.ndim < 3:
        return values
    return unpad_trajectories(values, masks)


def _as_std_vector(
    value: float | Sequence[float],
    num_actions: int,
    name: str,
) -> torch.Tensor:
    """Broadcast a scalar or validate a length-``num_actions`` vector."""
    if isinstance(value, (list, tuple)):
        if len(value) != num_actions:
            raise ValueError(f"{name} length {len(value)} != num_actions {num_actions}")
        return torch.tensor([float(v) for v in value], dtype=torch.float32)
    return float(value) * torch.ones(num_actions, dtype=torch.float32)


class PerceptiveSonicTeacherActorCritic(nn.Module):
    """ActorCritic-compatible wrapper; PPO actions are residuals ``Δh`` or ``Δa``.

    - ``residual_mode=delta_h``: action dim = SONIC latent (e.g. 64); joints via FSQ+decode.
    - ``residual_mode=delta_a``: action dim = active joints (≤29); ``a = a_SONIC + λ Δa``
      after scatter (locked joints keep ``a_SONIC``).
    - Critic: privileged MLP.
    - ``std`` is always shape ``(num_actions,)`` (learnable per dim). ``init_noise_std`` /
      ``min_noise_std`` / ``max_noise_std`` may be scalars or per-dim vectors.
    """

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        perceptive_obs_cfg=None,
        sonic_module_cfg=None,
        env_config=None,
        algo_config=None,
        obs_dim_dict=None,
        critic_hidden_dims=(256, 256, 256),
        activation="elu",
        init_noise_std=0.05,
        noise_std_type="scalar",
        freeze_sonic=True,
        residual_scale=0.1,
        residual_mode: str = "delta_h",
        architecture: str = "baseline",
        train_action_std=True,
        max_noise_std=0.15,
        min_noise_std=0.001,
        num_joint_actions: int | None = None,
        enable_contact_predictor: bool = False,
        enable_foothold_critic: bool = False,
        enable_safety_critic: bool = False,
        **kwargs,
    ):
        super().__init__()
        if perceptive_obs_cfg is None:
            raise ValueError(
                "PerceptiveSonicTeacherActorCritic requires perceptive_obs_cfg."
            )

        self.perceptive_obs_cfg = to_config(perceptive_obs_cfg)
        self.residual_mode = str(residual_mode).strip().lower()
        self.architecture = str(architecture).strip().lower()
        # PPO / storage action dim = residual dim.
        self.num_actions = int(num_actions)
        # Isaac Lab JointPositionAction dim (G1-29).
        self.num_joint_actions = int(
            num_joint_actions if num_joint_actions is not None else 29
        )
        self.noise_std_type = noise_std_type
        self.distribution = None
        self._last_forward_output = None

        module_kwargs = {
            k: kwargs[k]
            for k in (
                "perceptive_dim",
                "adaptor_hidden_dims",
                "query_fusion_mode",
                "query_hidden_dims",
                "encoder_hidden_dims",
                "token_grid",
                "cnn_strides",
                "attn_heads",
                "intent_use_terrain_tokens",
                "delta_a_joint_group",
                "delta_a_active_joint_names",
                "enable_event_gru",
                "contact_event_dim",
                "gru_hidden",
                "a_sonic_bypass_attn",
                "a_feat_dim",
                "residual_mean_init_std",
                "intent_latent_dim",
                "enable_correction_decoder",
                "correction_decoder_hidden",
                "adaptor_embed_dim",
                "cross_attn_query",
                "foot_terrain_fusion",
                "foot_terrain_mlp_hidden_dim",
                "trunk_input",
                "a_sonic_history_length",
                "enable_shared_fsq",
                "fsq_dim",
                "fsq_levels",
                "enable_prediction_decoder",
                "action_decoder_hidden_dims",
                "prediction_decoder_hidden_dims",
                "proprio_frame_dim",
                "foot_patch_dim",
                "enable_foot_patch_recon",
                "foot_patch_recon_hidden_dim",
                "foot_recon_target",
                "enable_proprio_velocity_prediction",
                "enable_action_conditioned_prediction",
                "wm_feedback_dim",
            )
            if k in kwargs
        }
        self.actor_module = PerceptiveSonicTeacherModule(
            perceptive_obs_cfg=self.perceptive_obs_cfg,
            num_joint_actions=self.num_joint_actions,
            sonic_module_cfg=sonic_module_cfg,
            env_config=env_config,
            algo_config=algo_config,
            obs_dim_dict=obs_dim_dict,
            freeze_sonic=freeze_sonic,
            residual_scale=residual_scale,
            residual_mode=self.residual_mode,  # type: ignore[arg-type]
            architecture=self.architecture,  # type: ignore[arg-type]
            **module_kwargs,
        )
        adaptor = getattr(self.actor_module, "adaptor", None)
        self.is_recurrent = bool(getattr(adaptor, "enable_event_gru", False))
        self.contact_predictor = None
        if bool(enable_contact_predictor):
            raise ValueError("The released Teacher has no contact-prediction head")
        self.delta_a_active_joint_names = tuple(
            getattr(self.actor_module, "delta_a_active_joint_names", ())
        )
        expected = int(self.actor_module.policy_action_dim)
        if self.num_actions != expected:
            raise ValueError(
                f"Policy num_actions={self.num_actions} != residual dim={expected} "
                f"(residual_mode={self.residual_mode})."
            )

        self.critic = PerceptiveSonicTeacherCritic(
            num_critic_obs=num_critic_obs,
            hidden_dims=tuple(critic_hidden_dims),
            activation=activation,
        )
        self.foothold_critic = None
        if bool(enable_foothold_critic):
            self.foothold_critic = PerceptiveSonicTeacherCritic(
                num_critic_obs=num_critic_obs,
                hidden_dims=tuple(critic_hidden_dims),
                activation=activation,
            )
        self.safety_critic = None
        if bool(enable_safety_critic):
            self.safety_critic = PerceptiveSonicTeacherCritic(
                num_critic_obs=num_critic_obs,
                hidden_dims=tuple(critic_hidden_dims),
                activation=activation,
            )

        init_std = _as_std_vector(init_noise_std, self.num_actions, "init_noise_std")
        min_std = _as_std_vector(min_noise_std, self.num_actions, "min_noise_std")
        # max_noise_std <= 0 (scalar) disables the upper clamp (loco-style).
        if isinstance(max_noise_std, (list, tuple)):
            max_std = _as_std_vector(max_noise_std, self.num_actions, "max_noise_std")
            self._clamp_std_max = True
        else:
            max_val = float(max_noise_std)
            self._clamp_std_max = max_val > 0.0
            max_std = (
                max_val * torch.ones(self.num_actions, dtype=torch.float32)
                if self._clamp_std_max
                else torch.full((self.num_actions,), float("inf"), dtype=torch.float32)
            )
        if self._clamp_std_max and torch.any(max_std < min_std):
            raise ValueError("max_noise_std must be >= min_noise_std for all dims")
        self.register_buffer("_min_noise_std", min_std)
        self.register_buffer("_max_noise_std", max_std)

        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_std.clone(), requires_grad=train_action_std)
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(
                torch.log(init_std.clamp(min=1.0e-6)), requires_grad=train_action_std
            )
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}.")
        Normal.set_default_validate_args(False)

    def reset(self, dones=None):
        adaptor = getattr(self.actor_module, "adaptor", None)
        reset_fn = getattr(adaptor, "reset", None)
        if callable(reset_fn) and getattr(adaptor, "enable_event_gru", False):
            reset_fn(dones)
        hist_reset = getattr(self.actor_module, "reset_a_sonic_history", None)
        if callable(hist_reset):
            hist_reset(dones)

    def get_hidden_states(self):
        """Official PPO protocol: ``(hidden_a, hidden_c)``. Critic is feedforward."""
        adaptor = getattr(self.actor_module, "adaptor", None)
        getter = getattr(adaptor, "get_hidden_states", None)
        if not callable(getter):
            return None, None
        hidden_a = getter()
        if hidden_a is None:
            return None, None
        return hidden_a, torch.zeros_like(hidden_a)

    def trainable_parameters(self):
        """Parameters updated by Teacher PPO."""
        modules = [
            self.actor_module.perceptive_encoder,
            self.actor_module.adaptor,
            self.critic,
        ]
        if self.foothold_critic is not None:
            modules.append(self.foothold_critic)
        if self.safety_critic is not None:
            modules.append(self.safety_critic)
        for module in modules:
            yield from module.parameters()
        if self.noise_std_type == "scalar" and self.std.requires_grad:
            yield self.std
        elif self.noise_std_type == "log" and self.log_std.requires_grad:
            yield self.log_std

    def train(self, mode: bool = True):
        """Train trainable modules; keep frozen SONIC backbone in eval."""
        super().train(mode)
        self.actor_module.sonic.train(mode)
        return self

    @property
    def action_mean(self):
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self):
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self):
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)

    def _parse_observations(self, observations, extras=None) -> dict[str, torch.Tensor]:
        if isinstance(observations, torch.Tensor):
            return unflatten_perceptive_obs(observations, self.perceptive_obs_cfg)
        return assemble_perceptive_obs_dict(
            observations, extras, self.perceptive_obs_cfg
        )

    def _actor_forward(self, observations, extras=None, **kwargs) -> torch.Tensor:
        time_batch = kwargs.pop("time_batch", None)
        a_sonic_hist = kwargs.get("a_sonic_hist")
        if isinstance(observations, torch.Tensor) and observations.ndim == 3:
            time_len, n_traj, obs_dim = observations.shape
            observations = observations.reshape(time_len * n_traj, obs_dim)
            time_batch = (int(time_len), int(n_traj))
            if torch.is_tensor(a_sonic_hist) and a_sonic_hist.ndim == 3:
                kwargs["a_sonic_hist"] = a_sonic_hist.reshape(time_len * n_traj, -1)
        obs_dict = self._parse_observations(observations, extras)
        if time_batch is not None:
            kwargs["time_batch"] = time_batch
        output = self.actor_module(obs_dict, return_dict=True, **kwargs)
        self._last_forward_output = output
        return output["action_mean"]

    def update_distribution(self, observations, extras=None, **kwargs):
        mean = self._actor_forward(observations, extras=extras, **kwargs)
        min_std = self._min_noise_std
        max_std = self._max_noise_std
        if self.noise_std_type == "scalar":
            with torch.no_grad():
                if self._clamp_std_max:
                    self.std.clamp_(min_std, max_std)
                else:
                    self.std.clamp_(min=min_std)
            std = self.std.expand_as(mean)
        else:
            with torch.no_grad():
                log_min = torch.log(min_std.clamp(min=1.0e-8))
                if self._clamp_std_max:
                    log_max = torch.log(max_std.clamp(min=1.0e-8))
                    self.log_std.clamp_(log_min, log_max)
                else:
                    self.log_std.clamp_(min=log_min)
            std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, extras=None, **kwargs):
        """Sample residual (``Δh`` or ``Δa``) as PPO action."""
        self.update_distribution(observations, extras=extras, **kwargs)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, observations, extras=None, **kwargs):
        """Deterministic residual mean."""
        return self._actor_forward(observations, extras=extras, **kwargs)

    def temporal_mean_forward(self, observations):
        """Extra differentiable forward without replacing the live PPO caches.

        Only feed-forward delta-a / one-frame SONIC history is supported. Never
        call update_distribution here: it samples/clamps std and changes the
        distribution whose log-probability graph PPO is about to backpropagate.
        """
        actor = self.actor_module
        if (
            self.is_recurrent
            or actor.residual_mode != "delta_a"
            or getattr(actor, "a_sonic_history_length", 1) != 1
        ):
            raise ValueError(
                "Temporal mean loss requires feed-forward delta_a with single-frame SONIC history"
            )
        cached = [
            (module, name, value)
            for module in (self, actor, actor.adaptor)
            for name, value in vars(module).items()
            if name.startswith("last_") or name.startswith("_last_")
        ]
        try:
            self._actor_forward(observations, update_a_sonic_hist=False)
            return self._last_forward_output
        finally:
            for module, name, value in cached:
                setattr(module, name, value)

    def residual_to_joint_actions(self, residual_flat: torch.Tensor) -> torch.Tensor:
        """Convert flat residual to joint targets using the last forward cache."""
        return self.actor_module.residual_to_joint_actions(residual_flat)

    def act_env(self, observations, extras=None, **kwargs) -> torch.Tensor:
        """Sample residual then map to joint actions for ``env.step``."""
        residual = self.act(observations, extras=extras, **kwargs)
        return self.residual_to_joint_actions(residual)

    def act_inference_env(self, observations, extras=None, **kwargs) -> torch.Tensor:
        """Mean residual then map to joint actions (play / eval)."""
        residual = self.act_inference(observations, extras=extras, **kwargs)
        return self.residual_to_joint_actions(residual)

    def _critic_values(self, net: nn.Module, critic_observations, masks=None):
        value = net(critic_observations)
        return unpad_recurrent_values(value, masks)

    def evaluate(self, critic_observations, **kwargs):
        heads = self.evaluate_groups(critic_observations, **kwargs)
        value = heads[0]
        for extra in heads[1:]:
            value = value + extra
        return value

    def evaluate_groups(self, critic_observations, **kwargs):
        """Per-head values: main critic, optional foothold, optional safety.

        Head order matches GroupedGAE: remainder / foothold-terms / safety-terms.
        Each head is ``(N, 1)``.
        """
        masks = kwargs.get("masks")
        heads = [self._critic_values(self.critic, critic_observations, masks=masks)]
        if self.foothold_critic is not None:
            heads.append(
                self._critic_values(
                    self.foothold_critic, critic_observations, masks=masks
                )
            )
        if self.safety_critic is not None:
            heads.append(
                self._critic_values(
                    self.safety_critic, critic_observations, masks=masks
                )
            )
        return tuple(heads)

    def get_actions_log_prob(self, actions):
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def get_last_forward_output(self):
        return self._last_forward_output

    def load_state_dict(self, state_dict, strict=True):
        """Load Teacher weights and/or official SONIC ATM ``policy_state_dict`` keys."""

        if "policy_state_dict" in state_dict:
            state_dict = state_dict["policy_state_dict"]
        elif "actor_model_state_dict" in state_dict:
            state_dict = state_dict["actor_model_state_dict"]

        sonic_state = {}
        reference_sonic_state = {}
        other_state = {}
        for key, value in state_dict.items():
            # Official SONIC ckpts may carry a joint-space ``std`` with a different
            # shape; skip those. Teacher resume ckpts have residual ``std`` matching
            # ``num_actions`` — must load so exploration noise is inherited.
            if key in ("std", "log_std"):
                param = getattr(self, key, None)
                if (
                    param is not None
                    and torch.is_tensor(value)
                    and tuple(value.shape) == tuple(param.shape)
                ):
                    other_state[key] = value
                continue
            if key.startswith("actor_module.sonic.sonic."):
                sonic_state[key.replace("actor_module.sonic.sonic.", "", 1)] = value
            elif key.startswith("actor_module.reference_sonic.sonic."):
                reference_sonic_state[
                    key.replace("actor_module.reference_sonic.sonic.", "", 1)
                ] = value
            elif key.startswith("actor_module.") and not key.startswith(
                (
                    "actor_module.perceptive_encoder.",
                    "actor_module.adaptor.",
                    "actor_module.sonic.",
                )
            ):
                sonic_state[key.replace("actor_module.", "", 1)] = value
            else:
                other_state[key] = value

        if sonic_state:
            self.actor_module.sonic.load_sonic_state_dict(sonic_state, strict=False)
        reference_sonic = getattr(self.actor_module, "reference_sonic", None)
        if reference_sonic is not None and (reference_sonic_state or sonic_state):
            reference_sonic.load_sonic_state_dict(
                reference_sonic_state or sonic_state, strict=False
            )
        if other_state:
            # Truthy → OnPolicyRunner.load will also restore optimizer / iter.
            super().load_state_dict(other_state, strict=False)
            return True
        return False
