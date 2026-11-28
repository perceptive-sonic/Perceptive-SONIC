# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Terrain-token attention and the shared residual actor trunk."""

from __future__ import annotations

import torch
import torch.nn as nn


def _init_residual_mean_head(linear: nn.Linear, output_std: float) -> None:
    scale = float(output_std)
    if scale < 0.0:
        raise ValueError("residual_mean_init_std must be nonnegative")
    if scale == 0.0:
        nn.init.zeros_(linear.weight)
    else:
        nn.init.normal_(linear.weight, mean=0.0, std=scale / linear.in_features**0.5)
    nn.init.zeros_(linear.bias)


class PerceptiveSonicTeacherIntentAdaptor(nn.Module):
    """Fuse SONIC, proprioception, and terrain features into a joint residual."""

    def __init__(
        self,
        joint_dim: int,
        latent_dim: int,
        proprio_seq_dim: int,
        sequence_length: int,
        token_dim: int,
        foot_xy_dim: int = 0,
        hidden_dims: tuple[int, ...] = (256, 256),
        activation: str = "SiLU",
        embed_dim: int | None = None,
        num_heads: int = 4,
        out_dim: int | None = None,
        residual_mean_init_std: float = 0.0,
        cross_attn_query: str = "proprio_only",
        foot_xy_norm_scale: float = 0.75,
        foot_xy_norm_origin_xy: tuple[float, float] = (0.25, 0.0),
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            raise TypeError(f"Unexpected adaptor arguments: {sorted(kwargs)}")
        if cross_attn_query not in ("foot_xy_dual", "proprio_only"):
            raise ValueError("The released adaptor supports FootQ or ProprioQ queries")
        self.joint_dim = int(joint_dim)
        self.latent_dim = int(latent_dim)
        self.proprio_seq_dim = int(proprio_seq_dim)
        self.sequence_length = int(sequence_length)
        self.token_dim = int(token_dim)
        self.a_sonic_history_length = 1
        self.a_input_dim = self.joint_dim
        self.query_fusion_mode = "branch_mlp"
        self.cross_attn_query = cross_attn_query
        self.trunk_input = "h_ctx_a_proprio"
        self.foot_terrain_fusion = "cross_attention"
        self.foot_xy_dim = int(foot_xy_dim)
        self.foot_xy_norm_scale = float(foot_xy_norm_scale)
        self.foot_xy_norm_origin_xy = tuple(float(v) for v in foot_xy_norm_origin_xy)
        self.out_dim = int(out_dim if out_dim is not None else self.joint_dim)
        self.enable_event_gru = False
        self.foot_recon_target = "patch"
        self.path_state_trunk = None
        self.last_next_state_pred = {}
        self.last_foot_patch_pred = None
        self.last_proprio_velocity_pred = None
        self.last_fsq_aux = {}
        self.last_foot_ctx = None
        self.last_ctx = None
        self.last_query = None
        self.last_pre_trunk = None
        self.last_attn_weights = None
        self.record_attn_weights = False

        widths = tuple(int(v) for v in hidden_dims) or (256, 256)
        self.embed_dim = int(embed_dim if embed_dim is not None else widths[0])
        if self.embed_dim % int(num_heads) != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.cross_attn_query == "foot_xy_dual":
            expected = 7 * self.sequence_length
            if self.foot_xy_dim not in (0, expected):
                raise ValueError(f"foot_xy_dim must be {expected}")
            self.foot_xy_dim = expected
            if self.token_dim % int(num_heads) != 0:
                raise ValueError("token_dim must be divisible by num_heads")

        act_cls = getattr(nn, activation)
        proprio_flat_dim = self.sequence_length * self.proprio_seq_dim
        self.a_proj = nn.Sequential(
            nn.Linear(self.a_input_dim, self.embed_dim),
            act_cls(),
            nn.LayerNorm(self.embed_dim),
        )
        self.h_proj = nn.Sequential(
            nn.Linear(self.latent_dim, self.embed_dim),
            act_cls(),
            nn.LayerNorm(self.embed_dim),
        )
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_flat_dim, 2 * self.embed_dim),
            act_cls(),
            nn.Linear(2 * self.embed_dim, self.embed_dim),
            act_cls(),
            nn.LayerNorm(self.embed_dim),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(self.token_dim, self.embed_dim),
            act_cls(),
            nn.LayerNorm(self.embed_dim),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim, num_heads=int(num_heads), batch_first=True
        )
        self.attn_norm = nn.LayerNorm(self.embed_dim)

        self.foot_query_encoder = None
        self.foot_side_embed = None
        self.foot_token_attn = None
        self.foot_attn_norm = None
        self.foot_ctx_gate = None
        self.ctx_up = None
        if self.cross_attn_query == "foot_xy_dual":
            self.foot_query_encoder = nn.Sequential(
                nn.Linear(5 * self.sequence_length, 128),
                act_cls(),
                nn.Linear(128, self.token_dim),
                act_cls(),
                nn.LayerNorm(self.token_dim),
            )
            self.foot_side_embed = nn.Parameter(torch.zeros(2, self.token_dim))
            nn.init.normal_(self.foot_side_embed, std=0.02)
            self.foot_token_attn = nn.MultiheadAttention(
                embed_dim=self.token_dim, num_heads=int(num_heads), batch_first=True
            )
            self.foot_attn_norm = nn.LayerNorm(self.token_dim)
            self.foot_ctx_gate = nn.Sequential(
                nn.Linear(2 * self.token_dim, self.token_dim),
                act_cls(),
                nn.Linear(self.token_dim, 2),
            )
            self.ctx_up = nn.Sequential(
                nn.Linear(self.token_dim, self.embed_dim),
                act_cls(),
                nn.LayerNorm(self.embed_dim),
            )

        self.pre_trunk_dim = 4 * self.embed_dim
        trunk_layers: list[nn.Module] = []
        last_dim = self.pre_trunk_dim
        for width in widths:
            trunk_layers.extend((nn.Linear(last_dim, width), act_cls()))
            last_dim = width
        self.trunk = nn.Sequential(*trunk_layers)
        self.feature_dim = last_dim
        self.out_proj = nn.Linear(last_dim, self.out_dim)
        _init_residual_mean_head(self.out_proj, residual_mean_init_std)

    def _attend_tokens(
        self, attn: nn.MultiheadAttention, query: torch.Tensor, tokens: torch.Tensor
    ) -> torch.Tensor:
        output, weights = attn(
            query,
            tokens,
            tokens,
            need_weights=self.record_attn_weights,
            average_attn_weights=True,
        )
        self.last_attn_weights = weights.detach() if weights is not None else None
        return output

    def _foot_xy_dual_context(
        self,
        terrain_tokens: torch.Tensor,
        foot_xy_scanner: torch.Tensor | None,
        batch: int,
    ) -> torch.Tensor:
        if foot_xy_scanner is None:
            raise ValueError("FootQ requires foot_xy_scanner")
        if foot_xy_scanner.ndim == 2:
            hist = foot_xy_scanner.reshape(batch, self.sequence_length, 7)
        elif foot_xy_scanner.ndim == 3 and foot_xy_scanner.shape[-1] == 7:
            hist = foot_xy_scanner
        else:
            raise ValueError("foot_xy_scanner must be (B,T,7) or (B,T*7)")
        if hist.shape[1] != self.sequence_length:
            raise ValueError("foot_xy_scanner history length mismatch")
        xy = hist[..., :4]
        base = hist[..., 4:7]
        ox, oy = self.foot_xy_norm_origin_xy
        origin = xy.new_tensor((ox, oy, ox, oy))
        xy = (xy - origin) / max(self.foot_xy_norm_scale, 1e-6)
        left = torch.cat((xy[..., :2], base), dim=-1).reshape(batch, -1)
        right = torch.cat((xy[..., 2:4], base), dim=-1).reshape(batch, -1)
        q = torch.stack(
            (self.foot_query_encoder(left), self.foot_query_encoder(right)), dim=1
        )
        q = q + self.foot_side_embed.unsqueeze(0)
        self.last_query = q
        if terrain_tokens.shape[-1] != self.token_dim:
            raise ValueError("Terrain token width does not match FootQ")
        attended = self._attend_tokens(self.foot_token_attn, q, terrain_tokens)
        contexts = self.foot_attn_norm(q + attended)
        self.last_foot_ctx = contexts
        logits = self.foot_ctx_gate(torch.cat((contexts[:, 0], contexts[:, 1]), dim=-1))
        weight = torch.softmax(logits, dim=-1)
        pooled = weight[:, 0:1] * contexts[:, 0] + weight[:, 1:2] * contexts[:, 1]
        return self.ctx_up(pooled)

    def forward(
        self,
        a_sonic: torch.Tensor,
        h_ref: torch.Tensor,
        terrain_tokens: torch.Tensor,
        proprio_seq: torch.Tensor,
        foothold_intent: torch.Tensor | None = None,
        foot_scans: torch.Tensor | None = None,
        foot_xy_scanner: torch.Tensor | None = None,
        motion_ref: torch.Tensor | None = None,
        control_intent: torch.Tensor | None = None,
        contact_event: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        hidden_states: torch.Tensor | tuple | None = None,
        time_batch: tuple[int, int] | None = None,
        wm_feedback: torch.Tensor | None = None,
        return_pre_trunk: bool = False,
    ) -> torch.Tensor:
        batch = a_sonic.shape[0]
        action = a_sonic.reshape(batch, -1)
        if action.shape[-1] != self.a_input_dim or terrain_tokens.ndim != 3:
            raise ValueError("Invalid action or terrain-token shape")
        proprio = proprio_seq.reshape(batch, -1)
        e_h = self.h_proj(h_ref.reshape(batch, -1))
        e_a = self.a_proj(action)
        e_p = self.proprio_proj(proprio)
        if self.cross_attn_query == "foot_xy_dual":
            context = self._foot_xy_dual_context(terrain_tokens, foot_xy_scanner, batch)
        else:
            query = e_p.unsqueeze(1)
            self.last_query = query
            keys = self.token_proj(terrain_tokens)
            attended = self._attend_tokens(self.cross_attn, query, keys)
            context = self.attn_norm(query + attended).squeeze(1)
        self.last_ctx = context
        fused = torch.cat((e_h, context, e_a, e_p), dim=-1)
        self.last_pre_trunk = fused
        if return_pre_trunk:
            return fused
        return self.out_proj(self.trunk(fused))

    def reset(self, dones=None) -> None:
        del dones

    def get_hidden_states(self):
        return None
