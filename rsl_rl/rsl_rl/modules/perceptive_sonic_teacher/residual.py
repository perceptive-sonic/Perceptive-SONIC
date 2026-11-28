# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Latent residual injection for Perceptive SONIC Teacher."""

from __future__ import annotations

import torch


def apply_latent_residual(
    h_ref: torch.Tensor,
    delta_h: torch.Tensor,
    residual_scale: float = 0.1,
) -> torch.Tensor:
    """Apply scaled residual: ``h_tilde = h_ref + λ * Δh``.

    Parameters
    ----------
    h_ref:
        Pre-quant SONIC latent.
    delta_h:
        Raw adaptor output (same shape as ``h_ref``, or broadcastable).
    residual_scale:
        Global residual strength ``λ`` (default ``0.1``).
    """
    return h_ref + residual_scale * delta_h
