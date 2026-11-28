# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""SONIC backbone wrapper for Perceptive SONIC Teacher.

The default path freezes the encoder, quantizer, and decoder. An optional
decoder path accepts terrain context while keeping the encoder frozen.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from rsl_rl.modules.sonic.token_module import UniversalTokenModule
from rsl_rl.modules.sonic.utils import freeze_module, to_config


class FrozenSonicBackbone(nn.Module):
    """Thin wrapper around :class:`UniversalTokenModule`.

    Parameters
    ----------
    freeze:
        If True, freeze the entire SONIC model.
    freeze_encoders_fsq:
        If True (and ``freeze`` is False), freeze encoders + FSQ tokenizer only,
        leaving decoders free for selective unfreeze.
    """

    def __init__(
        self,
        sonic: UniversalTokenModule | None = None,
        *,
        env_config=None,
        algo_config=None,
        obs_dim_dict=None,
        sonic_module_cfg=None,
        freeze: bool = True,
        freeze_encoders_fsq: bool = False,
        **kwargs,
    ):
        super().__init__()
        if sonic is None:
            sonic_module_cfg = dict(to_config(sonic_module_cfg or {}))
            sonic = UniversalTokenModule(
                env_config=env_config,
                algo_config=algo_config or {},
                obs_dim_dict=obs_dim_dict,
                **sonic_module_cfg,
                **kwargs,
            )
        self.sonic = sonic
        self._freeze_sonic = bool(freeze)
        self._freeze_encoders_fsq = bool(freeze_encoders_fsq)
        self._terrain_ctx_dim = int(
            self.sonic.decoders.feature_dims_map.get("terrain_ctx", 0) or 0
        )

        if self._freeze_sonic:
            freeze_module(self.sonic)
        elif self._freeze_encoders_fsq:
            freeze_module(self.sonic.encoders)
            freeze_module(self.sonic.tokenizer)

    def train(self, mode: bool = True):
        """Keep frozen SONIC parts in eval even when the parent policy trains."""
        super().train(mode)
        if self._freeze_sonic:
            self.sonic.eval()
        elif self._freeze_encoders_fsq:
            self.sonic.encoders.eval()
            self.sonic.tokenizer.eval()
        return self

    @property
    def max_num_tokens(self) -> int:
        return int(self.sonic.max_num_tokens)

    @property
    def token_dim(self) -> int:
        return int(self.sonic.token_dim)

    @property
    def latent_dim(self) -> int:
        return self.max_num_tokens * self.token_dim

    @property
    def terrain_ctx_dim(self) -> int:
        return int(self._terrain_ctx_dim)

    def _prepare_sonic_input(self, input_data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        proprio = input_data.get("actor_obs", input_data.get("proprio_seq"))
        if proprio is None:
            raise KeyError("SONIC input requires 'actor_obs' or 'proprio_seq'.")
        if proprio.ndim == 2:
            proprio = proprio.unsqueeze(1)
        tokenizer = input_data["tokenizer"]
        if tokenizer.ndim == 2:
            tokenizer = tokenizer.unsqueeze(1)
        return {"actor_obs": proprio, "tokenizer": tokenizer}

    def encode_pre_quant(self, input_data: dict[str, torch.Tensor]) -> torch.Tensor:
        """Motion reference ``M_t`` -> continuous pre-quant latent ``h_ref``."""
        sonic_input = self._prepare_sonic_input(input_data)
        batch_size, seq_len = sonic_input["actor_obs"].shape[:2]
        tokenizer_obs = self.sonic.parse_tokenizer_obs(sonic_input)
        frame_mask, _ = self.sonic._create_frame_and_token_masks(tokenizer_obs)
        encoder_masks = self.sonic.encoders.create_masks(tokenizer_obs)

        probs = self.sonic.encoders.encoder_sample_probs or {}
        encoder_names = [
            name
            for name in self.sonic.encoders.encoders_to_iterate
            if float(probs.get(name, 0.0)) > 0.0
        ]
        if not encoder_names:
            encoder_names = list(self.sonic.encoders.encoders_to_iterate)

        encoded_latents: dict[str, torch.Tensor] = {}
        active_masks: dict[str, Any] = {}
        for encoder_name in encoder_names:
            latent = self.sonic.encode(
                encoder_name,
                tokenizer_obs,
                encoder_masks[encoder_name],
                no_quantization=True,
                frame_mask=frame_mask,
            )
            encoded_latents[encoder_name] = latent
            active_masks[encoder_name] = encoder_masks[encoder_name]
        return self.sonic.encoders.assemble_tokens(encoded_latents, active_masks, batch_size, seq_len)

    def quantize(self, h: torch.Tensor) -> torch.Tensor:
        """FSQ quantize ``h`` -> discrete tokens."""
        flat = h.reshape(-1, self.max_num_tokens, self.token_dim)
        z = self.sonic.tokenizer(flat)
        return z.reshape_as(h)

    def decode(
        self,
        tokens: torch.Tensor,
        input_data: dict[str, torch.Tensor],
        sequence_center_index: int = 0,
        terrain_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode tokens (+ proprio history [+ optional terrain_ctx]) -> joint targets."""
        proprio_seq = input_data.get("proprio_flat", input_data.get("proprio_seq", input_data.get("actor_obs")))
        if proprio_seq is None:
            raise KeyError("Decode requires 'proprio_flat', 'proprio_seq', or 'actor_obs'.")
        if proprio_seq.ndim == 2:
            flat_proprio = proprio_seq.unsqueeze(1)
        else:
            flat_proprio = proprio_seq.reshape(proprio_seq.shape[0], 1, -1)

        tokenizer = input_data["tokenizer"]
        if tokenizer.ndim == 2:
            tokenizer = tokenizer.unsqueeze(1)
        if tokenizer.shape[1] == 1:
            current_tokenizer = tokenizer
            center = 0
        else:
            center = int(sequence_center_index)
            current_tokenizer = tokenizer[:, center : center + 1]

        if tokens.ndim == 3:
            current_tokens = tokens.unsqueeze(1)
        elif tokens.shape[1] == 1:
            current_tokens = tokens
        else:
            current_tokens = tokens[:, center : center + 1]

        decode_input = {
            "actor_obs": flat_proprio,
            "tokenizer": current_tokenizer,
        }
        batch_size, seq_len = flat_proprio.shape[:2]
        tokenizer_obs = self.sonic.parse_tokenizer_obs(decode_input)
        proprioception = torch.cat(
            [decode_input[key] for key in self.sonic.proprioception_features], dim=-1
        )
        all_tokens = current_tokens.reshape(batch_size, seq_len, self.max_num_tokens, self.token_dim)
        full_decode = {
            "token": all_tokens,
            "token_flattened": all_tokens.reshape(*all_tokens.shape[:-2], -1),
            "proprioception": proprioception,
        }
        full_decode.update(tokenizer_obs)

        needs_ctx = "terrain_ctx" in self.sonic.decoders.input_features.get("g1_dyn", [])
        if needs_ctx:
            ctx_dim = int(self._terrain_ctx_dim) or int(
                self.sonic.decoders.feature_dims_map.get("terrain_ctx", 0)
            )
            if terrain_ctx is None:
                terrain_ctx = flat_proprio.new_zeros(batch_size, ctx_dim)
            if terrain_ctx.ndim == 2:
                terrain_ctx = terrain_ctx.unsqueeze(1)
            elif terrain_ctx.ndim == 3 and terrain_ctx.shape[1] != seq_len:
                terrain_ctx = terrain_ctx[:, :1]
            full_decode["terrain_ctx"] = terrain_ctx

        decoded_outputs = self.sonic.decoders(full_decode)
        action = self.sonic.decoders.action_from_decoded(decoded_outputs)
        if action is not None and action.ndim == 3:
            action = action.squeeze(1)
        return action

    def freeze_non_decoder(self, trainable_decoder: str = "g1_dyn") -> None:
        """Freeze encoders/FSQ/other decoders; leave ``trainable_decoder`` trainable."""
        freeze_module(self.sonic.encoders)
        freeze_module(self.sonic.tokenizer)
        for name, module in self.sonic.decoders.items():
            if name == trainable_decoder:
                for param in module.parameters():
                    param.requires_grad = True
                module.train()
            else:
                freeze_module(module)
        self._freeze_sonic = False
        self._freeze_encoders_fsq = True

    def load_sonic_state_dict(self, state_dict: dict[str, Any], strict: bool = False):
        """Load official SONIC weights; surgically fill extended ``g1_dyn`` first layer."""
        if self._terrain_ctx_dim <= 0:
            return self.sonic.load_state_dict(state_dict, strict=strict)

        sd = dict(state_dict)
        weight_key = "decoders.g1_dyn.module.0.weight"
        bias_key = "decoders.g1_dyn.module.0.bias"
        first = self.sonic.decoders["g1_dyn"].module[0]
        if not isinstance(first, nn.Linear):
            return self.sonic.load_state_dict(state_dict, strict=strict)

        if weight_key in sd and torch.is_tensor(sd[weight_key]):
            w_ckpt = sd.pop(weight_key)
            with torch.no_grad():
                first.weight.zero_()
                old_in = int(w_ckpt.shape[1])
                if old_in > first.in_features:
                    raise RuntimeError(
                        f"g1_dyn ckpt in_features={old_in} > extended {first.in_features}"
                    )
                first.weight[:, :old_in].copy_(w_ckpt)
                if bias_key in sd and torch.is_tensor(sd[bias_key]):
                    first.bias.copy_(sd.pop(bias_key))
        return self.sonic.load_state_dict(sd, strict=False)
