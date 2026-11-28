# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""V0 Student actor: depth tokens + Intent residual Δa (deployable perception).

Mirrors R3A Teacher Intent with the single substitution height_map → depth, and
always injects raw ``motion_ref`` into the query (Teacher R3A adaptor skips it).
"""

from __future__ import annotations

from contextlib import nullcontext

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from rsl_rl.modules.perceptive_sonic_teacher.adaptor import (
    PerceptiveSonicTeacherIntentAdaptor,
)
from rsl_rl.modules.perceptive_sonic_teacher.encoder import (
    PerceptiveSonicTeacherSpatialEncoder,
)
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import (
    G1_29DOF_JOINT_ORDER,
    resolve_delta_a_active_joints,
    scatter_delta_a,
)
from rsl_rl.modules.perceptive_sonic_teacher.sonic_backbone import FrozenSonicBackbone
from rsl_rl.modules.perceptive_sonic_teacher.utils import (
    build_perceptive_env_config,
    prod_dims,
    reshape_proprio_sequence,
)
from rsl_rl.modules.sonic.utils import to_config


class PerceptiveSonicStudentModule(nn.Module):
    """Deployable Student core (supervised Δa; no critic / PPO).

    ::

        h_ref, a_SONIC = frozen SONIC(M_ref, proprio)     # no_grad
        tokens = SpatialCNN(depth)                        # trainable
              # depth: last frame (C=1) or T-frame stack (C=T)
        q = MLP([a_SONIC; h_ref; proprio; motion_ref])
        Δa = ZeroInitMLP([q; CrossAttn(q, tokens)])
        a  = a_SONIC + λ Δa
    """

    def __init__(
        self,
        perceptive_obs_cfg,
        num_joint_actions: int = 29,
        sonic_module_cfg=None,
        env_config=None,
        algo_config=None,
        obs_dim_dict=None,
        freeze_sonic: bool = True,
        residual_scale: float = 1.0,
        perceptive_dim: int | None = None,
        adaptor_hidden_dims: tuple[int, ...] = (256, 256),
        adaptor_embed_dim: int | None = None,
        query_fusion_mode: str = "branch_mlp",
        query_hidden_dims: tuple[int, ...] | None = None,
        cross_attn_query: str = "default",
        trunk_input: str = "query_ctx",
        token_grid: tuple[int, int] = (4, 4),
        cnn_strides: tuple[int, int] = (2, 2),
        attn_heads: int = 4,
        delta_a_joint_group: str | None = "all",
        delta_a_active_joint_names: Sequence[str] | None = None,
        depth_in_channels: int = 1,
        depth_use_full_sequence: bool = False,
        depth_temporal_attention: bool = False,
        enable_foot_patch_recon: bool = False,
        foot_recon_target: str = "patch",
        foot_patch_dim: int = 18,
        enable_proprio_velocity_prediction: bool = False,
        enable_action_conditioned_prediction: bool = False,
        wm_feedback_dim: int = 0,
        **kwargs,
    ):
        super().__init__()
        del kwargs

        self.perceptive_obs_cfg = to_config(perceptive_obs_cfg)
        self.residual_scale = float(residual_scale)
        self.num_joint_actions = int(num_joint_actions)
        self.residual_mode = "delta_a"
        self.architecture = "intent"

        if perceptive_dim is None:
            perceptive_dim = int(self.perceptive_obs_cfg.get("perceptive_dim", 64))
        self.perceptive_dim = int(perceptive_dim)

        env_config = to_config(
            env_config
            or build_perceptive_env_config(
                self.perceptive_obs_cfg, self.num_joint_actions
            )
        )
        if obs_dim_dict is None:
            sonic_actor_obs_dim = int(self.perceptive_obs_cfg.sequence_length) * int(
                self.perceptive_obs_cfg.actor_obs_dim
            )
            obs_dim_dict = {"actor_obs": sonic_actor_obs_dim}
            for name in self.perceptive_obs_cfg.motion_ref_names:
                obs_dim_dict[name] = prod_dims(
                    self.perceptive_obs_cfg.motion_ref_dims[name]
                )

        sonic_module_cfg = to_config(sonic_module_cfg or {})
        sonic_module_cfg.setdefault("body_action_dim", self.num_joint_actions)
        sonic_module_cfg.setdefault("meta_action_dim", self.num_joint_actions)

        self.sonic = FrozenSonicBackbone(
            env_config=env_config,
            algo_config=algo_config or {},
            obs_dim_dict=obs_dim_dict,
            sonic_module_cfg=sonic_module_cfg,
            freeze=freeze_sonic,
        )

        if depth_use_full_sequence and int(depth_in_channels) <= 1:
            self.depth_in_channels = max(
                1, int(self.perceptive_obs_cfg.get("height_map_sequence_length", 1))
            )
        else:
            self.depth_in_channels = max(1, int(depth_in_channels))
        self.depth_use_full_sequence = bool(depth_use_full_sequence)
        if depth_temporal_attention:
            raise ValueError("The released Student uses depth frames as CNN channels")
        self.depth_temporal_attention = False
        self.depth_encoder = PerceptiveSonicTeacherSpatialEncoder(
            height_map_shape=self.perceptive_obs_cfg.height_map_shape,
            perceptive_dim=self.perceptive_dim,
            token_grid=tuple(int(v) for v in token_grid),
            cnn_strides=tuple(int(v) for v in cnn_strides),
            sequence_center_index=self.perceptive_obs_cfg.get(
                "height_map_center_index",
                self.perceptive_obs_cfg.sequence_center_index,
            ),
            in_channels=self.depth_in_channels,
            use_full_sequence=self.depth_use_full_sequence,
        )
        # Alias so shared tooling that expects ``perceptive_encoder`` keeps working.
        self.perceptive_encoder = self.depth_encoder

        self.latent_dim = int(self.sonic.latent_dim)
        active_idx, active_names = resolve_delta_a_active_joints(
            joint_order=G1_29DOF_JOINT_ORDER,
            joint_group=delta_a_joint_group,
            active_joint_names=delta_a_active_joint_names,
            num_joint_actions=self.num_joint_actions,
        )
        self.delta_a_joint_group = delta_a_joint_group or "all"
        self.delta_a_active_joint_names = tuple(active_names)
        self.register_buffer(
            "delta_a_active_indices",
            torch.tensor(active_idx, dtype=torch.long),
            persistent=False,
        )
        residual_out_dim = len(active_idx)

        if (
            query_fusion_mode != "branch_mlp"
            or query_hidden_dims is not None
            or trunk_input != "h_ctx_a_proprio"
            or cross_attn_query != "proprio_only"
            or foot_recon_target != "patch"
            or any(
                (
                    enable_foot_patch_recon,
                    enable_proprio_velocity_prediction,
                    enable_action_conditioned_prediction,
                    wm_feedback_dim,
                )
            )
        ):
            raise ValueError("The released Student uses four-stream ProprioQ fusion")

        adaptor_kwargs: dict[str, Any] = {}
        if adaptor_embed_dim is not None:
            adaptor_kwargs["embed_dim"] = int(adaptor_embed_dim)
        self.adaptor = PerceptiveSonicTeacherIntentAdaptor(
            joint_dim=self.num_joint_actions,
            latent_dim=self.latent_dim,
            proprio_seq_dim=self.perceptive_obs_cfg.proprio_seq_dim,
            sequence_length=self.perceptive_obs_cfg.sequence_length,
            token_dim=self.perceptive_dim,
            hidden_dims=adaptor_hidden_dims,
            cross_attn_query=cross_attn_query,
            num_heads=int(attn_heads),
            out_dim=residual_out_dim,
            **adaptor_kwargs,
        )
        self.policy_action_dim = int(residual_out_dim)
        self._last_forward_output: dict[str, Any] | None = None

    @property
    def sequence_center_index(self) -> int:
        return int(self.perceptive_obs_cfg.sequence_center_index)

    def expand_delta_a(self, residual_flat: torch.Tensor) -> torch.Tensor:
        delta_active = residual_flat.reshape(residual_flat.shape[0], -1)
        if delta_active.shape[-1] == self.num_joint_actions:
            return delta_active
        return scatter_delta_a(
            delta_active, self.delta_a_active_indices, self.num_joint_actions
        )

    def _proprio_sequence(self, proprio_seq: torch.Tensor) -> torch.Tensor:
        term_dims = self.perceptive_obs_cfg.get("proprio_term_dims")
        return reshape_proprio_sequence(
            proprio_seq,
            sequence_length=int(self.perceptive_obs_cfg.sequence_length),
            proprio_dim=int(self.perceptive_obs_cfg.proprio_seq_dim),
            term_dims=term_dims,
        )

    def _encode_h_ref(self, input_data: dict[str, torch.Tensor]) -> torch.Tensor:
        h_ref = self.sonic.encode_pre_quant(input_data)
        if h_ref.shape[1] > 1:
            center = self.sequence_center_index
            return h_ref[:, center : center + 1]
        return h_ref

    def _decode_baseline(
        self, h_ref: torch.Tensor, input_data: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_ref = self.sonic.quantize(h_ref)
        a_sonic = self.sonic.decode(
            z_ref, input_data, sequence_center_index=self.sequence_center_index
        )
        return a_sonic, z_ref

    def forward(
        self,
        input_data: dict[str, torch.Tensor],
        return_dict: bool = True,
        **kwargs,
    ):
        # Imagination needs derivatives through frozen SONIC with respect to
        # predicted proprioception. Freezing parameters alone preserves these.
        differentiable_sonic = bool(kwargs.pop("differentiable_sonic", False))
        if differentiable_sonic and any(
            p.requires_grad for p in self.sonic.parameters()
        ):
            raise ValueError("differentiable_sonic requires frozen SONIC parameters")
        with nullcontext() if differentiable_sonic else torch.no_grad():
            h_ref_step = self._encode_h_ref(input_data)
            a_sonic, z_ref = self._decode_baseline(h_ref_step, input_data)

        # Depth is packaged under ``height_map`` by student obs assembler.
        depth_tokens = self.depth_encoder(input_data["height_map"])
        proprio_hist = self._proprio_sequence(input_data["proprio_seq"])
        residual = self.adaptor(
            a_sonic,
            h_ref_step,
            depth_tokens,
            proprio_hist,
            motion_ref=input_data.get("tokenizer"),
            wm_feedback=kwargs.get("wm_feedback"),
        )
        residual_flat = residual.reshape(residual.shape[0], -1)
        output = {
            "action_mean": residual_flat,
            "delta_a": residual_flat,
            # The ``delta_h`` key aliases joint residuals for shared losses.
            "delta_h": residual_flat,
            "delta_h_flat": residual_flat,
            "a_sonic": a_sonic,
            "h_ref": h_ref_step,
            "terrain_tokens": depth_tokens,
            "depth_tokens": depth_tokens,
            "z_ref": z_ref,
            "input_data": input_data,
            "residual_mode": self.residual_mode,
            "architecture": self.architecture,
        }
        pre_trunk = getattr(self.adaptor, "last_pre_trunk", None)
        if torch.is_tensor(pre_trunk):
            output["pre_trunk"] = pre_trunk
        if self.adaptor.path_state_trunk is not None:
            output["foot_path_height_pred"] = self.adaptor.last_foot_patch_pred
            output["next_state_pred"] = self.adaptor.last_next_state_pred
        if torch.is_tensor(self.adaptor.last_proprio_velocity_pred):
            output["proprio_velocity_pred"] = self.adaptor.last_proprio_velocity_pred
        adaptor_ctx = getattr(self.adaptor, "last_ctx", None)
        if torch.is_tensor(adaptor_ctx):
            # Same trunk-interface slot as Teacher (ProprioQ on depth tokens).
            output["ctx"] = adaptor_ctx
        adaptor_query = getattr(self.adaptor, "last_query", None)
        if torch.is_tensor(adaptor_query):
            # Student proprioQ ``(B,1,embed_dim)`` for optional FootQ DAgger align.
            output["query"] = adaptor_query
        self._last_forward_output = output
        if return_dict:
            return output
        return residual_flat

    def residual_to_joint_actions(
        self,
        residual_flat: torch.Tensor,
        input_data: dict[str, torch.Tensor] | None = None,
        h_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_data is None or h_ref is None:
            last = self._last_forward_output
            if last is None:
                raise RuntimeError(
                    "residual_to_joint_actions requires a prior forward or explicit inputs."
                )
            if input_data is None:
                input_data = last["input_data"]
            if h_ref is None:
                h_ref = last["h_ref"]

        with torch.no_grad():
            last = self._last_forward_output
            if (
                last is not None
                and "a_sonic" in last
                and last["a_sonic"].shape[0] == residual_flat.shape[0]
            ):
                a_sonic = last["a_sonic"]
            else:
                a_sonic, _ = self._decode_baseline(h_ref, input_data)
            delta_a = self.expand_delta_a(residual_flat)
            return a_sonic + self.residual_scale * delta_a

    def get_last_forward_output(self) -> dict[str, Any] | None:
        return self._last_forward_output

    def trainable_parameters(self):
        yield from self.depth_encoder.parameters()
        yield from self.adaptor.parameters()
