"""RSL-RL policy wrapper for frozen SONIC low-level controllers."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Any, cast

from rsl_rl.modules.sonic.token_module import UniversalTokenModule
from rsl_rl.modules.sonic.utils import ConfigDict, filter_state_dict, freeze_module, to_config
from rsl_rl.utils import resolve_nn_activation


def _flatten_dim_dict(dim_dict):
    return {key: int(torch.tensor(value).prod().item()) for key, value in dim_dict.items()}


def build_sonic_env_config(tokenizer_obs_dims, tokenizer_obs_names, actor_obs_dim, num_actions):
    """Build the minimal config object expected by :class:`UniversalTokenModule`."""

    tokenizer_obs_dims = cast(Any, to_config(tokenizer_obs_dims))
    tokenizer_obs_names = list(tokenizer_obs_names) if tokenizer_obs_names is not None else list(tokenizer_obs_dims.keys())
    return ConfigDict(
        {
            "robot": {
                "actions_dim": num_actions,
                "algo_obs_dim_dict": {
                    "actor_obs": actor_obs_dim,
                    "tokenizer": sum(int(torch.tensor(tokenizer_obs_dims[name]).prod().item()) for name in tokenizer_obs_names),
                },
            },
            "obs": {
                "group_obs_dims": {"tokenizer": tokenizer_obs_dims},
                "group_obs_names": {"tokenizer": tokenizer_obs_names},
            },
        }
    )


class SonicActorCritic(nn.Module):
    """ActorCritic-compatible wrapper around SONIC's universal-token module.

    The actor side is exposed as ``actor_module`` to match GR00T SONIC
    checkpoints saved from ``gear_sonic.trl.modules.actor_critic_modules.Actor``.
    """

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        env_config=None,
        algo_config=None,
        obs_dim_dict=None,
        tokenizer_obs_dims=None,
        tokenizer_obs_names=None,
        actor_obs_dim=None,
        sonic_module_cfg=None,
        critic_hidden_dims=(256, 256, 256),
        activation="elu",
        init_noise_std=1.0,
        noise_std_type="scalar",
        freeze_sonic=True,
        **kwargs,
    ):
        super().__init__()
        if tokenizer_obs_dims is None and env_config is None:
            raise ValueError("SonicActorCritic requires tokenizer_obs_dims or env_config.")

        env_config = cast(Any, env_config)
        tokenizer_obs_dims = cast(Any, to_config(tokenizer_obs_dims or env_config.obs.group_obs_dims["tokenizer"]))
        tokenizer_obs_names = tokenizer_obs_names or list(tokenizer_obs_dims.keys())
        tokenizer_dim = sum(int(torch.tensor(tokenizer_obs_dims[name]).prod().item()) for name in tokenizer_obs_names)
        actor_obs_dim = actor_obs_dim if actor_obs_dim is not None else num_actor_obs - tokenizer_dim
        if actor_obs_dim <= 0:
            raise ValueError(
                "Invalid SONIC observation split. Provide actor_obs_dim and tokenizer_obs_dims "
                "so flat observations can be split into actor_obs + tokenizer."
            )

        self.actor_obs_dim = actor_obs_dim
        self.tokenizer_obs_dim = tokenizer_dim
        self.num_actions = num_actions
        self.noise_std_type = noise_std_type
        self.distribution = None

        env_config = cast(Any, to_config(env_config)) if env_config is not None else build_sonic_env_config(
            tokenizer_obs_dims, tokenizer_obs_names, actor_obs_dim, num_actions
        )
        obs_dim_dict = obs_dim_dict or _flatten_dim_dict(env_config.robot.algo_obs_dim_dict)
        sonic_module_cfg = cast(dict[str, Any], to_config(sonic_module_cfg or {}))
        self.actor_module = UniversalTokenModule(
            env_config=env_config,
            algo_config=algo_config or {},
            obs_dim_dict=obs_dim_dict,
            **sonic_module_cfg,
        )
        if freeze_sonic:
            freeze_module(self.actor_module)

        critic_layers = []
        activation_module = resolve_nn_activation(activation)
        critic_layers.append(nn.Linear(num_critic_obs, critic_hidden_dims[0]))
        critic_layers.append(activation_module)
        for index, hidden_dim in enumerate(critic_hidden_dims):
            if index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(hidden_dim, 1))
            else:
                critic_layers.append(nn.Linear(hidden_dim, critic_hidden_dims[index + 1]))
                critic_layers.append(resolve_nn_activation(activation))
        self.critic = nn.Sequential(*critic_layers)

        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions), requires_grad=not freeze_sonic)
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)), requires_grad=not freeze_sonic)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}.")
        Normal.set_default_validate_args(False)

    def _as_obs_dict(self, observations):
        if isinstance(observations, dict):
            obs_dict = observations.copy()
        else:
            actor_obs = observations[..., : self.actor_obs_dim]
            tokenizer = observations[..., self.actor_obs_dim : self.actor_obs_dim + self.tokenizer_obs_dim]
            obs_dict = {"actor_obs": actor_obs, "tokenizer": tokenizer}

        squeezed = False
        for key, value in list(obs_dict.items()):
            if value.ndim == 2:
                obs_dict[key] = value.unsqueeze(1)
                squeezed = True
        return obs_dict, squeezed

    def reset(self, dones=None):
        pass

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

    def _actor_forward(self, observations, **kwargs):
        obs_dict, squeezed = self._as_obs_dict(observations)
        actions = self.actor_module(obs_dict, **kwargs)
        if actions is None:
            raise RuntimeError("SONIC actor_module did not produce an action. Check that a g1_dyn decoder is configured.")
        if squeezed:
            actions = actions.squeeze(1)
        return actions

    def update_distribution(self, observations):
        mean = self._actor_forward(observations)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        else:
            std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, observations):
        return self._actor_forward(observations)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)

    def get_actions_log_prob(self, actions):
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def load_state_dict(self, state_dict, strict=True):
        """Load native RSL-RL or GR00T SONIC actor checkpoint keys."""

        if "policy_state_dict" in state_dict:
            state_dict = state_dict["policy_state_dict"]
        elif "actor_model_state_dict" in state_dict:
            state_dict = state_dict["actor_model_state_dict"]

        if any(key.startswith("actor_module.") for key in state_dict):
            load_state = {}
            for key, value in state_dict.items():
                if not key.startswith(("actor_module.", "std", "log_std", "critic.")):
                    continue
                if key.startswith("actor_module.quantizer."):
                    key = key.replace("actor_module.quantizer.", "actor_module.tokenizer.quantizer.", 1)
                load_state[key] = value
            super().load_state_dict(load_state, strict=False if strict else strict)
            return False

        actor_state = filter_state_dict(state_dict, "actor")
        if actor_state:
            self.actor_module.load_state_dict(actor_state, strict=strict)
            return False

        super().load_state_dict(state_dict, strict=strict)
        return True
