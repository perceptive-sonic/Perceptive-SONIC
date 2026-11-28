"""SONIC universal tokenizer module."""

from __future__ import annotations

import torch.nn as nn

from rsl_rl.modules.sonic.utils import custom_instantiate


class SonicUniversalTokenizer(nn.Module):
    """Finite-scalar tokenizer used between SONIC encoders and decoders."""

    def __init__(self, quantizer_cfg=None, fsq_level_list=None):
        super().__init__()
        self.quantizer = custom_instantiate(quantizer_cfg, levels=fsq_level_list) if quantizer_cfg is not None else None

    @property
    def levels(self):
        return getattr(self.quantizer, "levels", None)

    def forward(self, latent):
        if self.quantizer is None:
            return latent
        quantized_codes, _ = self.quantizer(latent)
        return quantized_codes.contiguous()
