# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Privileged terrain encoder and residual actor around frozen SONIC."""

from __future__ import annotations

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
    build_perceptive_obs_cfg,
    prod_dims,
    reshape_proprio_sequence,
)
from rsl_rl.modules.sonic.utils import to_config


class PerceptiveSonicTeacherModule(nn.Module):
    """Map privileged height scans to joint residuals over frozen SONIC actions."""

    def __init__(
        self,
        perceptive_obs_cfg,
        num_joint_actions: int,
        sonic_module_cfg=None,
        env_config=None,
        algo_config=None,
        obs_dim_dict=None,
        freeze_sonic: bool = True,
        residual_scale: float = 0.1,
        residual_mode: str = "delta_a",
        architecture: str = "intent",
        perceptive_dim: int | None = None,
        adaptor_hidden_dims: tuple[int, ...] = (256, 256),
        query_fusion_mode: str = "branch_mlp",
        query_hidden_dims: tuple[int, ...] | None = None,
        token_grid: tuple[int, int] = (4, 4),
        cnn_strides: tuple[int, int] = (2, 2),
        attn_heads: int = 4,
        intent_use_terrain_tokens: bool = True,
        delta_a_joint_group: str | None = None,
        delta_a_active_joint_names: Sequence[str] | None = None,
        a_sonic_bypass_attn: bool = False,
        a_feat_dim: int = 64,
        residual_mean_init_std: float = 0.0,
        adaptor_embed_dim: int | None = None,
        cross_attn_query: str = "foot_xy_dual",
        foot_terrain_fusion: str = "cross_attention",
        trunk_input: str = "h_ctx_a_proprio",
        a_sonic_history_length: int = 1,
        **kwargs,
    ):
        super().__init__()
        if residual_mode != "delta_a" or architecture != "intent":
            raise ValueError(
                "The released Teacher supports the intent joint-residual policy only"
            )
        if not freeze_sonic or not intent_use_terrain_tokens:
            raise ValueError(
                "The released Teacher requires frozen SONIC and terrain tokens"
            )
        if (
            cross_attn_query != "foot_xy_dual"
            or foot_terrain_fusion != "cross_attention"
        ):
            raise ValueError(
                "The released Teacher uses dual foot queries with cross-attention"
            )
        if (
            trunk_input != "h_ctx_a_proprio"
            or a_sonic_history_length != 1
            or query_fusion_mode != "branch_mlp"
            or query_hidden_dims is not None
            or a_sonic_bypass_attn
            or a_feat_dim != 64
        ):
            raise ValueError(
                "The released Teacher uses four-stream fusion and current SONIC action"
            )
        self.perceptive_obs_cfg = to_config(perceptive_obs_cfg)
        self.residual_scale = float(residual_scale)
        self.num_joint_actions = int(num_joint_actions)
        self.residual_mode = "delta_a"
        self.architecture = "intent"
        self.intent_use_terrain_tokens = True
        self.train_sonic_decoder = False
        self.reference_sonic = None
        self.a_sonic_history_length = 1
        self._last_forward_output: dict[str, Any] | None = None
        self._a_sonic_hist = None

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
            actor_dim = int(self.perceptive_obs_cfg.sequence_length) * int(
                self.perceptive_obs_cfg.actor_obs_dim
            )
            obs_dim_dict = {"actor_obs": actor_dim}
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
            freeze=True,
        )
        self.terrain_ctx_dim = 0
        self.perceptive_encoder = PerceptiveSonicTeacherSpatialEncoder(
            height_map_shape=self.perceptive_obs_cfg.height_map_shape,
            perceptive_dim=self.perceptive_dim,
            sequence_center_index=self.perceptive_obs_cfg.get(
                "height_map_center_index", self.perceptive_obs_cfg.sequence_center_index
            ),
            token_grid=tuple(int(v) for v in token_grid),
            cnn_strides=tuple(int(v) for v in cnn_strides),
        )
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
        self.policy_action_dim = len(active_idx)
        self.adaptor = PerceptiveSonicTeacherIntentAdaptor(
            joint_dim=self.num_joint_actions,
            latent_dim=self.latent_dim,
            proprio_seq_dim=self.perceptive_obs_cfg.proprio_seq_dim,
            sequence_length=self.perceptive_obs_cfg.sequence_length,
            token_dim=self.perceptive_dim,
            hidden_dims=adaptor_hidden_dims,
            num_heads=int(attn_heads),
            out_dim=self.policy_action_dim,
            residual_mean_init_std=float(residual_mean_init_std),
            foot_xy_dim=int(self.perceptive_obs_cfg.get("foot_xy_dim", 0)),
            cross_attn_query=cross_attn_query,
            embed_dim=int(adaptor_embed_dim) if adaptor_embed_dim is not None else None,
        )

    @property
    def sequence_center_index(self) -> int:
        return int(self.perceptive_obs_cfg.sequence_center_index)

    def reset_a_sonic_history(self, dones=None) -> None:
        del dones

    def expand_delta_a(self, residual_flat: torch.Tensor) -> torch.Tensor:
        delta = residual_flat.reshape(residual_flat.shape[0], -1)
        if delta.shape[-1] == self.num_joint_actions:
            return delta
        return scatter_delta_a(
            delta, self.delta_a_active_indices, self.num_joint_actions
        )

    def _proprio_sequence(self, proprio_seq: torch.Tensor) -> torch.Tensor:
        return reshape_proprio_sequence(
            proprio_seq,
            sequence_length=int(self.perceptive_obs_cfg.sequence_length),
            proprio_dim=int(self.perceptive_obs_cfg.proprio_seq_dim),
            term_dims=self.perceptive_obs_cfg.get("proprio_term_dims"),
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
        self, input_data: dict[str, torch.Tensor], return_dict: bool = True, **kwargs
    ):
        kwargs.pop("a_sonic_hist", None)
        kwargs.pop("update_a_sonic_hist", None)
        with torch.no_grad():
            h_ref = self._encode_h_ref(input_data)
            a_sonic, z_ref = self._decode_baseline(h_ref, input_data)
        terrain_tokens = self.perceptive_encoder(input_data["height_map"])
        proprio_hist = self._proprio_sequence(input_data["proprio_seq"])
        residual = self.adaptor(
            a_sonic.reshape(a_sonic.shape[0], -1),
            h_ref,
            terrain_tokens,
            proprio_hist,
            foot_xy_scanner=input_data.get("foot_xy_scanner"),
            motion_ref=input_data.get("tokenizer"),
            masks=kwargs.get("masks"),
            hidden_states=kwargs.get("hidden_states"),
            time_batch=kwargs.get("time_batch"),
        )
        residual_flat = (
            residual if residual.ndim == 3 else residual.reshape(residual.shape[0], -1)
        )
        output = {
            "action_mean": residual_flat,
            "delta_a": residual_flat,
            "delta_h": residual_flat,
            "delta_h_flat": residual_flat,
            "a_sonic": a_sonic,
            "a_sonic_hist": a_sonic.reshape(a_sonic.shape[0], -1).detach(),
            "h_ref": h_ref,
            "z_p": terrain_tokens.mean(dim=1),
            "terrain_tokens": terrain_tokens,
            "z_adapt": z_ref,
            "z_ref": z_ref,
            "input_data": input_data,
            "residual_mode": self.residual_mode,
            "architecture": self.architecture,
        }
        for source, target in (
            ("last_pre_trunk", "pre_trunk"),
            ("last_ctx", "ctx"),
            ("last_query", "query"),
            ("last_attn_weights", "attn_weights"),
        ):
            value = getattr(self.adaptor, source, None)
            if torch.is_tensor(value):
                output[target] = value
        self._last_forward_output = output
        return output if return_dict else residual_flat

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
                    "residual_to_joint_actions requires a prior forward pass"
                )
            input_data = last["input_data"] if input_data is None else input_data
            h_ref = last["h_ref"] if h_ref is None else h_ref
        with torch.no_grad():
            last = self._last_forward_output
            if last is not None and last["a_sonic"].shape[0] == residual_flat.shape[0]:
                a_sonic = last["a_sonic"]
            else:
                a_sonic, _ = self._decode_baseline(h_ref, input_data)
            return a_sonic + self.residual_scale * self.expand_delta_a(residual_flat)

    def get_last_forward_output(self) -> dict[str, Any] | None:
        return self._last_forward_output

    @classmethod
    def build_default_obs_cfg(cls, **kwargs):
        return build_perceptive_obs_cfg(**kwargs)
