"""SONIC decoder modules."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from rsl_rl.modules.sonic.encoder import set_fuzzy_config_params
from rsl_rl.modules.sonic.utils import custom_instantiate, to_config


logger = logging.getLogger(__name__)


class SonicDecoderModule(nn.ModuleDict):
    """Container for SONIC's named decoders."""

    def __init__(
        self,
        decoders_cfg,
        tokenizer_obs_dims,
        obs_dim_dict,
        actions_dim,
        token_dim,
        max_num_tokens,
        proprioception_features=None,
        meta_action_dim=None,
        body_action_dim=None,
        hand_action_dim=None,
        active_decoders=None,
        extra_feature_dims=None,
    ):
        super().__init__()
        self.decoders_cfg = to_config(decoders_cfg or {})
        self.tokenizer_obs_dims = tokenizer_obs_dims
        self.obs_dim_dict = obs_dim_dict or {}
        self.actions_dim = actions_dim
        self.meta_action_dim = meta_action_dim or actions_dim
        self.body_action_dim = body_action_dim or 29
        self.hand_action_dim = hand_action_dim or 14
        self.token_dim = token_dim
        self.max_num_tokens = max_num_tokens
        self.proprioception_features = proprioception_features or ["actor_obs"]
        self.extra_feature_dims = {
            str(k): int(v) for k, v in dict(extra_feature_dims or {}).items()
        }
        self.input_features = {}
        self.output_features = {}
        self.output_feature_dims = {}
        self.cond_features = {}
        self.mask_features = {}
        self.active_decoders = set(active_decoders) if active_decoders is not None else None
        self.feature_dims_map = self._build_feature_dims()
        self._build()

    def _feature_dim(self, feature_name):
        return int(self.tokenizer_obs_dims[feature_name][-1])

    def _build_feature_dims(self):
        proprioception_dim = sum(
            int(self.obs_dim_dict[key]) for key in self.proprioception_features if key in self.obs_dim_dict
        ) or int(self.obs_dim_dict.get("actor_obs", 0))
        feature_dims = {
            "proprioception": proprioception_dim,
            "token": self.token_dim,
            "token_flattened": self.token_dim * self.max_num_tokens,
            "action": self.actions_dim,
            "meta_action": self.meta_action_dim,
            "body_action": self.body_action_dim,
            "hand_action": self.hand_action_dim,
        }
        for key, dims in self.tokenizer_obs_dims.items():
            feature_dims.setdefault(key, dims[-1])
        feature_dims.update(self.extra_feature_dims)
        return feature_dims

    def _build(self):
        for decoder_name, decoder_config in self.decoders_cfg.items():
            input_features = decoder_config.get("inputs", [])
            output_features = decoder_config.get("outputs", [])
            cond_features = decoder_config.get("conds", [])

            input_dim = sum(int(self.feature_dims_map[key]) for key in input_features)
            output_dims = {}
            output_dim = 0
            for key in output_features:
                if key in self.feature_dims_map:
                    dim = int(self.feature_dims_map[key])
                else:
                    dim = int(self.tokenizer_obs_dims[key][-1])
                output_dims[key] = dim
                output_dim += dim

            params = decoder_config["params"].copy()
            set_fuzzy_config_params(params, ["input_dim"], input_dim)
            set_fuzzy_config_params(params, ["output_dim"], output_dim)
            if cond_features:
                params["external_cond_dim"] = sum(self._feature_dim(key) for key in cond_features)

            decoder = custom_instantiate(params)
            self[decoder_name] = decoder
            self.input_features[decoder_name] = input_features
            self.output_features[decoder_name] = output_features
            self.output_feature_dims[decoder_name] = output_dims
            self.cond_features[decoder_name] = cond_features
            self.mask_features[decoder_name] = list(decoder_config.get("mask", []))
            logger.info("Initialized SONIC decoder %s with inputs %s", decoder_name, input_features)

    def names_to_run(self):
        return self.active_decoders if self.active_decoders is not None else self.keys()

    def decode(self, decoder_name, decode_input_dict, token_mask=None):
        """Run one named decoder and split its output by feature name."""

        decoder_input = torch.cat([decode_input_dict[key] for key in self.input_features[decoder_name]], dim=-1)
        kwargs = {}
        cond_features = self.cond_features.get(decoder_name, [])
        if cond_features:
            kwargs["external_cond"] = torch.cat([decode_input_dict[key] for key in cond_features], dim=-1)
        if token_mask is not None and self.mask_features.get(decoder_name):
            kwargs["token_mask"] = token_mask

        output = self[decoder_name](decoder_input, **kwargs)
        output_dict = {}
        offset = 0
        for key, dim in self.output_feature_dims[decoder_name].items():
            output_dict[key] = output[..., offset : offset + dim]
            offset += dim
        return output_dict

    def forward(self, decode_input_dict, token_mask=None):
        return {name: self.decode(name, decode_input_dict, token_mask=token_mask) for name in self.names_to_run()}

    @staticmethod
    def action_from_decoded(decoded_outputs):
        """Extract the control action from SONIC decoder outputs."""

        action_mean = None
        if "g1_dyn" in decoded_outputs:
            dyn_out = decoded_outputs["g1_dyn"]
            if "body_action" in dyn_out:
                action_mean = dyn_out["body_action"]
            elif "meta_action" in dyn_out:
                action_mean = dyn_out["meta_action"]
            else:
                action_mean = dyn_out["action"]

            if "hand_dyn" in decoded_outputs and "hand_action" in decoded_outputs["hand_dyn"]:
                action_mean = torch.cat([action_mean, decoded_outputs["hand_dyn"]["hand_action"]], dim=-1)
        return action_mean
