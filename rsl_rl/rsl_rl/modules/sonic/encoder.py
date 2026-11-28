"""SONIC encoder modules."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from rsl_rl.modules.sonic.utils import custom_instantiate, freeze_module, to_config


logger = logging.getLogger(__name__)


def set_fuzzy_config_params(config, candidate_keys, value):
    """Set dynamic config parameters when the key exists."""

    for key in candidate_keys:
        if key in config:
            config[key] = value
    return config


class SonicEncoderModule(nn.ModuleDict):
    """Container for SONIC's named encoders.

    This subclasses :class:`nn.ModuleDict` so checkpoint keys remain compatible
    with GR00T-style keys such as ``actor_module.encoders.g1.*``.
    """

    def __init__(
        self,
        encoders_cfg,
        tokenizer_obs_dims,
        token_dim,
        encoder_sample_probs=None,
        active_encoders=None,
    ):
        super().__init__()
        self.encoders_cfg = to_config(encoders_cfg or {})
        self.tokenizer_obs_dims = tokenizer_obs_dims
        self.token_dim = token_dim
        self.encoder_sample_probs = encoder_sample_probs or {name: 1.0 for name in self.encoders_cfg}
        self.sub_encoders = {}
        self.input_features = {}
        self.mask_features = {}
        self.encoders_to_iterate = []
        self.additive_encoders = {}
        self._build(active_encoders)

    def _feature_dim(self, feature_name):
        return int(self.tokenizer_obs_dims[feature_name][-1])

    def _build(self, active_encoders):
        for encoder_name, encoder_config in self.encoders_cfg.items():
            additive_to = encoder_config.get("additive_to", None)
            if additive_to is not None:
                self.additive_encoders.setdefault(additive_to, []).append(encoder_name)

        for encoder_name, encoder_config in self.encoders_cfg.items():
            if active_encoders is not None and encoder_name not in active_encoders:
                continue

            is_additive = encoder_config.get("additive_to", None) is not None
            sub_encoder_only = encoder_config.get("sub_encoder_only", False)
            if not is_additive and not sub_encoder_only:
                self.encoders_to_iterate.append(encoder_name)

            self.sub_encoders[encoder_name] = encoder_config.get("sub_encoders", [])
            input_features = encoder_config.get("inputs", [])
            output_features = encoder_config.get("outputs", [])
            self.input_features[encoder_name] = input_features
            self.mask_features[encoder_name] = list(encoder_config.get("mask", []))

            if self.sub_encoders[encoder_name]:
                continue

            input_dim = sum(self._feature_dim(key) for key in input_features)
            output_dim = sum(self._feature_dim(key) for key in output_features) if output_features else self.token_dim
            params = encoder_config["params"].copy()
            set_fuzzy_config_params(params, ["input_dim"], input_dim)
            set_fuzzy_config_params(params, ["output_dim"], output_dim)

            encoder = custom_instantiate(params)
            self[encoder_name] = encoder
            if encoder_config.get("freeze", False):
                freeze_module(encoder)
            logger.info("Initialized SONIC encoder %s with inputs %s", encoder_name, input_features)

    def create_masks(self, tokenizer_obs):
        """Create per-encoder masks from ``encoder_index`` tokenizer observations."""

        if len(self) == 1:
            return {list(self.keys())[0]: None}

        masks = {}
        if "encoder_index" not in tokenizer_obs:
            return {encoder_name: None for encoder_name in self.encoders_to_iterate}
        encoder_index = tokenizer_obs["encoder_index"]
        # Mixed G1/SMPL observations carry the same episode-level selector at
        # every future-reference frame: (B, S, F, 2).  An encoder mask is per
        # sequence, not per future frame, so reduce the redundant F dimension.
        if encoder_index.ndim >= 4:
            encoder_index = encoder_index[..., 0, :]
        for index, encoder_name in enumerate(self.encoder_sample_probs.keys()):
            masks[encoder_name] = encoder_index[..., index].bool().flatten()

        encoder_mask_combinations = [
            ("g1", "smpl", [("g1_has_smpl", "smpl", "g1")]),
            ("teleop", "smpl", [("teleop_has_smpl", "smpl", "teleop"), ("smpl_has_teleop", "teleop", "smpl")]),
            ("g1", "teleop", [("g1_has_teleop", "teleop", "g1")]),
            ("teleop", "g1", [("teleop_has_g1", "g1", "teleop")]),
            ("g1", "soma", [("g1_has_soma", "soma", "g1")]),
        ]
        for key1, key2, mask_defs in encoder_mask_combinations:
            if key1 in masks and key2 in masks:
                for mask_name, mask_src, mask_cond in mask_defs:
                    masks[mask_name] = masks[mask_src][masks[mask_cond]]
        return masks

    def encode_single(self, encoder_name, tokenizer_obs, encoder_mask=None, frame_mask=None):
        """Encode observations with one named encoder before quantization."""

        input_features = self.input_features[encoder_name]
        obs_list = [tokenizer_obs[key] for key in input_features]
        if "smpl" in encoder_name:
            max_ndim = max(obs.ndim for obs in obs_list)
            need_broadcast = any((obs.shape[-1] in (9, 12) and obs.ndim < max_ndim) for obs in obs_list)
            if need_broadcast:
                aligned_obs_list = []
                target_obs = next(obs for obs in obs_list if obs.ndim == max_ndim)
                temporal_dim = target_obs.shape[-2]
                for obs in obs_list:
                    if obs.shape[-1] in (9, 12) and obs.ndim < max_ndim:
                        while obs.ndim < max_ndim:
                            obs = obs.unsqueeze(-2)
                        expand_shape = list(obs.shape)
                        expand_shape[-2] = temporal_dim
                        obs = obs.expand(*expand_shape)
                    aligned_obs_list.append(obs)
                encoder_input = torch.cat(aligned_obs_list, dim=-1)
            else:
                encoder_input = torch.cat(obs_list, dim=-1)
        else:
            encoder_input = torch.cat(obs_list, dim=-1)
        encoder_input = encoder_input.reshape(-1, *encoder_input.shape[2:])
        if encoder_mask is not None:
            encoder_input = encoder_input[encoder_mask]
            frame_mask = frame_mask[encoder_mask] if frame_mask is not None else None

        if encoder_name in self:
            encoder = self[encoder_name]
            if frame_mask is not None and self.mask_features.get(encoder_name):
                return encoder(encoder_input, frame_mask=frame_mask)
            return encoder(encoder_input)

        latent = encoder_input
        for sub_encoder_name in self.sub_encoders[encoder_name]:
            latent = self[sub_encoder_name](latent)
        return latent

    def forward(self, encoder_name, tokenizer_obs, encoder_mask=None, frame_mask=None):
        """Encode with a base encoder plus any additive encoders."""

        latent = self.encode_single(encoder_name, tokenizer_obs, encoder_mask, frame_mask)
        for additive_encoder_name in self.additive_encoders.get(encoder_name, []):
            latent = latent + self.encode_single(additive_encoder_name, tokenizer_obs, encoder_mask, frame_mask)
        return latent

    @staticmethod
    def assemble_tokens(encoded_tokens, encoder_masks, batch_size, seq_len):
        """Scatter per-encoder token batches back into full batch order."""

        first_token = encoded_tokens[next(iter(encoded_tokens))]
        if len(encoded_tokens) == 1:
            return first_token.reshape(batch_size, seq_len, *first_token.shape[1:])

        all_tokens = torch.zeros(
            (batch_size * seq_len,) + first_token.shape[1:],
            dtype=first_token.dtype,
            device=first_token.device,
        )
        for encoder_name, tokens in encoded_tokens.items():
            all_tokens[encoder_masks[encoder_name]] = tokens
        return all_tokens.reshape(batch_size, seq_len, *first_token.shape[1:])
