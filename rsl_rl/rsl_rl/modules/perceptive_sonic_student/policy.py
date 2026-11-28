# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Student policy wrapper (deterministic Δa; BC / distill, not PPO)."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.perceptive_sonic_student.student_module import (
    PerceptiveSonicStudentModule,
)
from rsl_rl.modules.perceptive_sonic_student.utils import assemble_student_obs_dict
from rsl_rl.modules.perceptive_sonic_teacher.utils import unflatten_perceptive_obs
from rsl_rl.modules.sonic.utils import to_config


class PerceptiveSonicStudentPolicy(nn.Module):
    """Deployable Student: predicts ``μ_Δa`` from depth + proprio + motion_ref.

    Compatible with runner residual→joint conversion. No critic / action noise
    (V0 is supervised BC).
    """

    is_recurrent = False
    loaded_teacher = False  # runner may set True after teacher load (distill gate)

    def __init__(
        self,
        num_actor_obs,
        num_actions,
        perceptive_obs_cfg=None,
        sonic_module_cfg=None,
        env_config=None,
        algo_config=None,
        obs_dim_dict=None,
        freeze_sonic: bool = True,
        residual_scale: float = 1.0,
        num_joint_actions: int | None = None,
        perceptive_obs_groups: dict | None = None,
        **kwargs,
    ):
        super().__init__()
        del num_actor_obs  # dims come from perceptive_obs_cfg resolved by runner
        if perceptive_obs_cfg is None:
            raise ValueError(
                "PerceptiveSonicStudentPolicy requires perceptive_obs_cfg."
            )

        self.perceptive_obs_cfg = to_config(perceptive_obs_cfg)
        self.perceptive_obs_groups = dict(perceptive_obs_groups or {})
        self.num_actions = None if num_actions is None else int(num_actions)
        self.num_joint_actions = int(
            num_joint_actions if num_joint_actions is not None else 29
        )
        self._last_forward_output = None

        module_kwargs = {
            k: kwargs[k]
            for k in (
                "perceptive_dim",
                "adaptor_hidden_dims",
                "adaptor_embed_dim",
                "query_fusion_mode",
                "query_hidden_dims",
                "cross_attn_query",
                "trunk_input",
                "token_grid",
                "cnn_strides",
                "attn_heads",
                "delta_a_joint_group",
                "delta_a_active_joint_names",
                "depth_in_channels",
                "depth_use_full_sequence",
                "depth_temporal_attention",
                "enable_action_conditioned_prediction",
                "enable_foot_patch_recon",
                "foot_patch_dim",
                "foot_recon_target",
                "enable_proprio_velocity_prediction",
            )
            if k in kwargs
        }
        self.student_module = PerceptiveSonicStudentModule(
            perceptive_obs_cfg=self.perceptive_obs_cfg,
            num_joint_actions=self.num_joint_actions,
            sonic_module_cfg=sonic_module_cfg,
            env_config=env_config,
            algo_config=algo_config,
            obs_dim_dict=obs_dim_dict,
            freeze_sonic=freeze_sonic,
            residual_scale=residual_scale,
            **module_kwargs,
        )
        # Alias used by residual→joint helpers shared with Teacher runner patterns.
        self.actor_module = self.student_module
        self.delta_a_active_joint_names = tuple(
            getattr(self.student_module, "delta_a_active_joint_names", ())
        )
        expected = int(self.student_module.policy_action_dim)
        if self.num_actions is None:
            self.num_actions = expected
        if self.num_actions != expected:
            raise ValueError(
                f"Student num_actions={self.num_actions} != residual dim={expected}."
            )

    def reset(self, dones=None):
        pass

    def trainable_parameters(self):
        yield from self.student_module.trainable_parameters()

    def train(self, mode: bool = True):
        super().train(mode)
        self.student_module.sonic.train(mode)
        return self

    def _parse_observations(self, observations, extras=None) -> dict[str, torch.Tensor]:
        if isinstance(observations, torch.Tensor):
            return unflatten_perceptive_obs(observations, self.perceptive_obs_cfg)
        return assemble_student_obs_dict(
            observations,
            extras,
            self.perceptive_obs_cfg,
            obs_groups=self.perceptive_obs_groups or None,
        )

    def _forward(self, observations, extras=None, **kwargs) -> torch.Tensor:
        obs_dict = self._parse_observations(observations, extras)
        output = self.student_module(obs_dict, return_dict=True, **kwargs)
        self._last_forward_output = output
        return output["action_mean"]

    def act(self, observations, extras=None, **kwargs):
        """BC / distill: deterministic mean (no exploration noise in V0)."""
        return self._forward(observations, extras=extras, **kwargs)

    def act_inference(self, observations, extras=None, **kwargs):
        return self._forward(observations, extras=extras, **kwargs)

    def residual_to_joint_actions(self, residual_flat: torch.Tensor) -> torch.Tensor:
        return self.student_module.residual_to_joint_actions(residual_flat)

    def act_env(self, observations, extras=None, **kwargs) -> torch.Tensor:
        residual = self.act(observations, extras=extras, **kwargs)
        return self.residual_to_joint_actions(residual)

    def act_inference_env(self, observations, extras=None, **kwargs) -> torch.Tensor:
        residual = self.act_inference(observations, extras=extras, **kwargs)
        return self.residual_to_joint_actions(residual)

    def get_last_forward_output(self):
        return self._last_forward_output

    def load_state_dict(self, state_dict, strict=True):
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        if "policy_state_dict" in state_dict:
            state_dict = state_dict["policy_state_dict"]

        sonic_state = {}
        other_state = {}
        for key, value in state_dict.items():
            if key.startswith("student_module.sonic.sonic."):
                sonic_state[key.replace("student_module.sonic.sonic.", "", 1)] = value
            elif key.startswith("actor_module.sonic.sonic."):
                # Allow loading SONIC weights copied from a Teacher ckpt prefix.
                sonic_state[key.replace("actor_module.sonic.sonic.", "", 1)] = value
            else:
                other_state[key] = value
        if sonic_state:
            self.student_module.sonic.load_sonic_state_dict(sonic_state, strict=False)
        if other_state:
            super().load_state_dict(other_state, strict=False)
            return True
        return False
