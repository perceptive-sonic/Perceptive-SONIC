"""SONIC backbone that wires encoder, universal tokenizer, and decoder modules."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from rsl_rl.modules.sonic.decoder import SonicDecoderModule
from rsl_rl.modules.sonic.encoder import SonicEncoderModule
from rsl_rl.modules.sonic.universal_tokenizer import SonicUniversalTokenizer
from rsl_rl.modules.sonic.utils import freeze_module, to_config


class UniversalTokenModule(nn.Module):
    """SONIC action-transform backbone.

    This module uses a clear component layout: ``encoders.*``,
    ``tokenizer.quantizer.*`` and ``decoders.*``. Legacy ``quantizer.*`` keys
    are remapped on load.
    """

    def __init__(
        self,
        env_config,
        algo_config=None,
        obs_dim_dict=None,
        module_dim_dict=None,
        proprioception_features=None,
        num_fsq_levels=5,
        fsq_level_list=16,
        max_num_tokens=None,
        down_t=2,
        num_future_frames=1,
        quantizer=None,
        encoders=None,
        decoders=None,
        aux_loss_func=None,
        aux_loss_coef=None,
        encoder_sample_probs=None,
        reencode_smpl_g1_recon=False,
        meta_action_dim=None,
        body_action_dim=None,
        hand_action_dim=None,
        stiff_compliance_threshold=0.01,
        optimize_encoders_ratio_for_CHIP=False,
        freeze_encoders=False,
        freeze_decoders=False,
        freeze_quantizer=False,
        active_encoders=None,
        active_decoders=None,
        extra_feature_dims=None,
        **kwargs,
    ):
        super().__init__()
        del kwargs  # Ignore unused ATM / Hydra extras.
        self.env_config = to_config(env_config)
        self.algo_config = to_config(algo_config or {})
        self.obs_dim_dict = obs_dim_dict or getattr(self.env_config.robot, "algo_obs_dim_dict", {})
        self.module_dim_dict = module_dim_dict or {}
        self.proprioception_features = proprioception_features or ["actor_obs"]
        self.encoders_cfg = to_config(encoders or {})
        self.decoders_cfg = to_config(decoders or {})
        self.encoder_sample_probs = encoder_sample_probs or {name: 1.0 for name in self.encoders_cfg}
        self.reencode_smpl_g1_recon = reencode_smpl_g1_recon
        self.stiff_compliance_threshold = stiff_compliance_threshold
        self.optimize_encoders_ratio_for_CHIP = optimize_encoders_ratio_for_CHIP
        self.aux_loss_coef = aux_loss_coef or {}
        self.num_future_frames = num_future_frames
        self.down_t = down_t

        self.tokenizer_obs_dims = self.env_config.obs.group_obs_dims["tokenizer"]
        self.tokenizer_obs_names = self.env_config.obs.group_obs_names["tokenizer"]
        self.tokenizer_obs_specs, self.tokenizer_obs_total_dim = self._build_tokenizer_obs_specs()

        self.actions_dim = self.env_config.robot.actions_dim
        if isinstance(fsq_level_list, int):
            fsq_level_list = [fsq_level_list] * num_fsq_levels
        self.num_fsq_levels = num_fsq_levels
        self.fsq_level_list = fsq_level_list
        self.token_dim = self.num_fsq_levels
        self.max_num_tokens = max_num_tokens or max(1, self.num_future_frames // (2**self.down_t))
        self.token_total_dim = self.token_dim * self.max_num_tokens

        self.encoders = SonicEncoderModule(
            encoders_cfg=self.encoders_cfg,
            tokenizer_obs_dims=self.tokenizer_obs_dims,
            token_dim=self.token_dim,
            encoder_sample_probs=self.encoder_sample_probs,
            active_encoders=active_encoders,
        )
        self.tokenizer = SonicUniversalTokenizer(quantizer_cfg=quantizer, fsq_level_list=fsq_level_list)
        self.decoders = SonicDecoderModule(
            decoders_cfg=self.decoders_cfg,
            tokenizer_obs_dims=self.tokenizer_obs_dims,
            obs_dim_dict=self.obs_dim_dict,
            actions_dim=self.actions_dim,
            token_dim=self.token_dim,
            max_num_tokens=self.max_num_tokens,
            proprioception_features=self.proprioception_features,
            meta_action_dim=meta_action_dim,
            body_action_dim=body_action_dim,
            hand_action_dim=hand_action_dim,
            active_decoders=active_decoders,
            extra_feature_dims=extra_feature_dims,
        )

        if freeze_encoders:
            freeze_module(self.encoders)
        if freeze_decoders:
            freeze_module(self.decoders)
        if freeze_quantizer:
            freeze_module(self.tokenizer)

        self.variable_frames_enabled = any(
            feats for feats in (*self.encoders.mask_features.values(), *self.decoders.mask_features.values())
        )
        if self.variable_frames_enabled:
            self.register_buffer("_frame_indices", torch.arange(self.num_future_frames).unsqueeze(0), persistent=False)

        self._last_encoded_tokens = None
        self._last_encoded_latents = None
        self._last_full_latent_flat = None

    @property
    def quantizer(self):
        """Compatibility accessor for the underlying FSQ quantizer."""

        return self.tokenizer.quantizer

    def _build_tokenizer_obs_specs(self):
        specs = []
        offset = 0
        for name in self.tokenizer_obs_names:
            dims = tuple(self.tokenizer_obs_dims[name])
            flat_dim = int(np.prod(dims))
            specs.append((name, offset, offset + flat_dim, dims))
            offset += flat_dim
        return tuple(specs), offset

    def parse_tokenizer_obs(self, input_data):
        tokenizer_obs = input_data["tokenizer"]
        assert self.tokenizer_obs_total_dim == tokenizer_obs.shape[-1], (
            f"{self.tokenizer_obs_total_dim=}, {tokenizer_obs.shape[-1]=}"
        )
        return {
            name: tokenizer_obs[..., start:end].reshape(tokenizer_obs.shape[:-1] + dims)
            for name, start, end, dims in self.tokenizer_obs_specs
        }

    def _create_frame_and_token_masks(self, tokenizer_obs):
        if not self.variable_frames_enabled or "command_num_frames" not in tokenizer_obs:
            return None, None
        num_frames = tokenizer_obs["command_num_frames"].reshape(-1, 1)
        frame_mask = self._frame_indices.to(num_frames.device) < num_frames
        frames_per_token = 2**self.down_t
        token_mask = frame_mask.reshape(-1, self.max_num_tokens, frames_per_token).all(dim=-1)
        return frame_mask, token_mask

    def encode(self, encoder_name, tokenizer_obs, encoder_mask=None, no_quantization=False, frame_mask=None):
        latent = self.encoders(encoder_name, tokenizer_obs, encoder_mask, frame_mask)
        if no_quantization:
            return latent
        return self.tokenizer(latent), latent

    def decode(self, decoder_name, decode_input_dict, token_mask=None):
        return self.decoders.decode(decoder_name, decode_input_dict, token_mask=token_mask)

    def forward(
        self,
        input_data,
        compute_aux_loss=False,
        return_dict=False,
        latent_residual=None,
        latent_residual_mode="post_quantization",
        **kwargs,
    ):
        batch_size, seq_len = input_data["actor_obs"].shape[:2]
        tokenizer_obs = self.parse_tokenizer_obs(input_data)
        proprioception = torch.cat([input_data[key] for key in self.proprioception_features], dim=-1)
        frame_mask, token_mask = self._create_frame_and_token_masks(tokenizer_obs)
        encoder_masks = self.encoders.create_masks(tokenizer_obs)

        encoded_tokens = {}
        encoded_latents = {}
        if latent_residual is not None and latent_residual_mode in ["pre_quantization", "pre_quantization_replace"]:
            residual_flat = latent_residual.reshape(batch_size * seq_len, self.max_num_tokens, self.token_dim)
            for encoder_name in self.encoders.encoders_to_iterate:
                encoder_mask = encoder_masks[encoder_name]
                latent = self.encode(
                    encoder_name,
                    tokenizer_obs,
                    encoder_mask,
                    no_quantization=True,
                    frame_mask=frame_mask,
                )
                masked_residual = residual_flat[encoder_mask] if encoder_mask is not None else residual_flat
                if latent.shape[0] > 0:
                    if latent_residual_mode == "pre_quantization":
                        latent = latent + masked_residual
                    elif latent_residual_mode == "pre_quantization_replace":
                        latent = masked_residual
                    else:
                        raise ValueError(f"Unknown latent_residual_mode: {latent_residual_mode}")
                encoded_tokens[encoder_name] = self.tokenizer(latent)
                encoded_latents[encoder_name] = latent
        else:
            for encoder_name in self.encoders.encoders_to_iterate:
                tokens, latents = self.encode(
                    encoder_name,
                    tokenizer_obs,
                    encoder_masks[encoder_name],
                    frame_mask=frame_mask,
                )
                encoded_tokens[encoder_name] = tokens
                encoded_latents[encoder_name] = latents

        all_tokens = self.encoders.assemble_tokens(encoded_tokens, encoder_masks, batch_size, seq_len)
        if latent_residual is not None and latent_residual_mode == "post_quantization":
            residual = latent_residual.reshape(batch_size, 1, self.max_num_tokens, self.token_dim)
            all_tokens = all_tokens + residual

        self._last_encoded_tokens = {key: value.detach().cpu() for key, value in encoded_tokens.items()}
        self._last_encoded_latents = {key: value.detach().cpu() for key, value in encoded_latents.items()}
        self._last_full_latent_flat = all_tokens.detach().reshape(*all_tokens.shape[:-2], -1)

        decode_input = {
            "token": all_tokens,
            "token_flattened": all_tokens.reshape(*all_tokens.shape[:-2], -1),
            "proprioception": proprioception,
        }
        decode_input.update(tokenizer_obs)
        decoded_outputs = self.decoders(decode_input, token_mask=token_mask)
        action_mean = self.decoders.action_from_decoded(decoded_outputs)

        if compute_aux_loss or return_dict:
            return {
                "action_mean": action_mean,
                "aux_losses": {},
                "aux_loss_coef": self.aux_loss_coef,
                "decoded_outputs": decoded_outputs,
                "tokenizer_obs": tokenizer_obs,
                "encoder_masks": encoder_masks,
                "encoded_tokens": encoded_tokens,
                "encoded_latents": encoded_latents,
                "encoders_cfg": self.encoders_cfg,
                "decoders_cfg": self.decoders_cfg,
            }
        return action_mean

    def forward_with_external_tokens(self, input_data: dict, external_tokens: torch.Tensor, return_dict=False, **kwargs):
        batch_size, seq_len = input_data["actor_obs"].shape[:2]
        tokenizer_obs = self.parse_tokenizer_obs(input_data)
        proprioception = torch.cat([input_data[key] for key in self.proprioception_features], dim=-1)
        all_tokens = external_tokens.reshape(batch_size, seq_len, self.max_num_tokens, self.token_dim)
        decode_input = {
            "token": all_tokens,
            "token_flattened": all_tokens.reshape(*all_tokens.shape[:-2], -1),
            "proprioception": proprioception,
        }
        decode_input.update(tokenizer_obs)
        decoded_outputs = self.decoders(decode_input)
        action_mean = self.decoders.action_from_decoded(decoded_outputs)
        if return_dict:
            return {"action_mean": action_mean, "decoded_outputs": decoded_outputs, "tokenizer_obs": tokenizer_obs}
        return action_mean

    def get_token_info(self):
        return {
            "token_dim": self.token_dim,
            "total_dim": self.token_total_dim,
            "num_levels": self.num_fsq_levels,
            "level_list": list(self.quantizer.levels) if hasattr(self.quantizer, "levels") else None,
            "model_available": True,
        }

    def load_state_dict(self, state_dict, strict=True):
        remapped_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("quantizer."):
                remapped_state_dict[f"tokenizer.{key}"] = value
            elif key.startswith("tokenizer.impl."):
                remapped_state_dict[key.replace("tokenizer.impl.", "tokenizer.quantizer.", 1)] = value
            else:
                remapped_state_dict[key] = value
        return super().load_state_dict(remapped_state_dict, strict=strict)
