# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Spatial height-map encoder for the privileged Teacher."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from rsl_rl.modules.sonic.utils import to_config
from rsl_rl.modules.perceptive_sonic_teacher.losses import (
    HEIGHT_SCANNER_FULL_SIZE_XY,
    HEIGHT_SCANNER_ORIGIN_XY,
    HEIGHT_SCANNER_RESOLUTION,
    height_scanner_grid_xy,
    height_token_robot_xy,
)


def _resolve_grid_shape(shape: Sequence[int]) -> tuple[int, int]:
    """Map configured height-map shape to a 2D grid ``(H, W)``."""

    shape = tuple(int(v) for v in shape)
    if len(shape) == 2:
        return shape[0], shape[1]
    if len(shape) == 1:
        n = shape[0]
        side = int(round(n**0.5))
        if side * side == n:
            return side, side
        for h in range(int(n**0.5), 0, -1):
            if n % h == 0:
                return h, n // h
        return 1, n
    raise ValueError(f"Unsupported height_map_shape rank {len(shape)}: {shape}")


class PerceptiveSonicTeacherSpatialEncoder(nn.Module):
    """Encode height/depth map into a spatial token grid + 2D positional encoding.

    Default: newest frame only as 1-channel CNN input (Teacher height).
    Optional ``use_full_sequence``: stack ``T`` history frames as Conv2d channels
    (Student depth history → still ``(B, Th*Tw, D)`` tokens).
    """

    def __init__(
        self,
        height_map_shape,
        perceptive_dim: int = 64,
        activation: str = "SiLU",
        cnn_channels: Sequence[int] = (32, 64),
        cnn_strides: Sequence[int] = (2, 2),
        token_grid: tuple[int, int] = (4, 4),
        sequence_center_index: int | None = None,
        proprio_seq_dim: int | None = None,
        sequence_length: int | None = None,
        hidden_dims: tuple[int, ...] | None = None,
        in_channels: int = 1,
        use_full_sequence: bool = False,
        scanner_full_size_xy: tuple[float, float] = HEIGHT_SCANNER_FULL_SIZE_XY,
        scanner_resolution: float = HEIGHT_SCANNER_RESOLUTION,
        scanner_origin_xy: tuple[float, float] = HEIGHT_SCANNER_ORIGIN_XY,
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            raise TypeError(f"Unexpected spatial encoder kwargs: {sorted(kwargs)}")
        del proprio_seq_dim, sequence_length, hidden_dims

        self.perceptive_obs_cfg = to_config(
            {
                "height_map_shape": tuple(height_map_shape),
                "perceptive_dim": perceptive_dim,
            }
        )
        self.height_map_shape = tuple(
            int(v) for v in self.perceptive_obs_cfg.height_map_shape
        )
        self.perceptive_dim = int(perceptive_dim)
        self.grid_h, self.grid_w = _resolve_grid_shape(self.height_map_shape)
        self.sequence_center_index = sequence_center_index
        self.token_h, self.token_w = int(token_grid[0]), int(token_grid[1])
        self.num_tokens = self.token_h * self.token_w
        self.in_channels = max(1, int(in_channels))
        self.use_full_sequence = bool(use_full_sequence)
        self.scanner_full_size_xy = (
            float(scanner_full_size_xy[0]),
            float(scanner_full_size_xy[1]),
        )
        self.scanner_resolution = float(scanner_resolution)
        self.scanner_origin_xy = (
            float(scanner_origin_xy[0]),
            float(scanner_origin_xy[1]),
        )

        channels = tuple(int(v) for v in cnn_channels)
        if len(channels) != 2:
            raise ValueError(f"Expected exactly 2 CNN channels, got {channels}.")
        strides = tuple(int(v) for v in cnn_strides)
        if len(strides) != 2 or any(v < 1 for v in strides):
            raise ValueError(f"Expected 2 positive CNN strides, got {strides}.")
        act_cls = getattr(nn, activation)
        c1, c2 = channels
        s1, s2 = strides
        self.cnn = nn.Sequential(
            nn.Conv2d(
                self.in_channels, c1, kernel_size=3, stride=s1, padding=1, bias=False
            ),
            nn.GroupNorm(num_groups=min(8, c1), num_channels=c1),
            act_cls(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=s2, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, c2), num_channels=c2),
            act_cls(),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d((self.token_h, self.token_w))
        self.token_proj = nn.Linear(c2, self.perceptive_dim)
        # Teacher torso height map is 1.5×1.5 m @ 0.1 m → 16×16. Only then
        # attach fixed yaw-aligned **robot/torso** PE(x,y)
        # (x ∈ [-0.50, 1.0], y ∈ [-0.75, 0.75] with origin +0.25). Depth /
        # atypical grids keep the unstructured learned pos_embed.
        gx, gy = height_scanner_grid_xy(
            full_size=self.scanner_full_size_xy,
            resolution=self.scanner_resolution,
        )
        scanner_hw = (int(gx.shape[0]), int(gx.shape[1]))
        self.use_scanner_xy_pe = (self.grid_h, self.grid_w) == scanner_hw
        self.xy_pe_proj: nn.Linear | None
        if self.use_scanner_xy_pe:
            token_xy = height_token_robot_xy(
                full_size=self.scanner_full_size_xy,
                resolution=self.scanner_resolution,
                token_grid=(self.token_h, self.token_w),
                scanner_origin_xy=self.scanner_origin_xy,
            )
            # Center-normalize by map half-extent so x≈[-1,1] despite asymmetric
            # robot-frame span [-0.50, 1.0] (center = scanner origin offset).
            half = torch.tensor(
                [
                    0.5 * self.scanner_full_size_xy[0],
                    0.5 * self.scanner_full_size_xy[1],
                ],
                dtype=token_xy.dtype,
            ).clamp_min(1.0e-6)
            origin = torch.tensor(self.scanner_origin_xy, dtype=token_xy.dtype)
            self.register_buffer("token_robot_xy", token_xy, persistent=False)
            self.register_buffer(
                "token_robot_xy_norm", (token_xy - origin) / half, persistent=False
            )
            # Back-compat aliases.
            self.register_buffer(
                "token_scanner_xy", token_xy - origin, persistent=False
            )
            self.register_buffer(
                "token_scanner_xy_norm", (token_xy - origin) / half, persistent=False
            )
            self.xy_pe_proj = nn.Linear(2, self.perceptive_dim)
            nn.init.normal_(self.xy_pe_proj.weight, std=0.02)
            nn.init.zeros_(self.xy_pe_proj.bias)
            self.pos_embed = None
        else:
            self.xy_pe_proj = None
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_tokens, self.perceptive_dim)
            )
            nn.init.normal_(self.pos_embed, std=0.02)

    def _select_current_frame(self, height_map: torch.Tensor) -> torch.Tensor:
        if height_map.ndim == 4:
            t = height_map.shape[1]
            idx = self._frame_index(t)
            return height_map[:, idx]
        if height_map.ndim == 3:
            if (
                height_map.shape[1] == self.grid_h
                and height_map.shape[2] == self.grid_w
            ):
                return height_map
            t = height_map.shape[1]
            idx = self._frame_index(t)
            return height_map[:, idx]
        return height_map

    def _frame_index(self, t: int) -> int:
        if self.sequence_center_index is None:
            return t - 1
        idx = int(self.sequence_center_index)
        if idx < 0:
            idx = t + idx
        return max(0, min(idx, t - 1))

    def _to_cnn_input(self, height_map: torch.Tensor) -> torch.Tensor:
        """Build ``(B, C, H, W)`` for the CNN."""
        if self.use_full_sequence:
            if height_map.ndim != 4:
                raise ValueError(
                    f"use_full_sequence expects height_map (B,T,H,W), got {tuple(height_map.shape)}"
                )
            b, t, h, w = height_map.shape
            if (h, w) != (self.grid_h, self.grid_w):
                raise ValueError(
                    f"Height-map spatial {h}x{w} != configured {self.grid_h}x{self.grid_w}."
                )
            if t != self.in_channels:
                if t > self.in_channels:
                    height_map = height_map[:, -self.in_channels :]
                else:
                    pad = self.in_channels - t
                    height_map = torch.cat(
                        [height_map[:, :1].expand(b, pad, h, w), height_map], dim=1
                    )
            return height_map

        frame = self._select_current_frame(height_map)
        if frame.ndim > 2:
            frame = frame.reshape(frame.shape[0], -1)
        expected = self.grid_h * self.grid_w
        if frame.shape[-1] != expected:
            raise ValueError(
                f"Height-map frame dim {frame.shape[-1]} != expected "
                f"grid {self.grid_h}x{self.grid_w}={expected}."
            )
        return frame.reshape(frame.shape[0], 1, self.grid_h, self.grid_w)

    def forward(
        self, height_map: torch.Tensor, cnn_chunk_size: int = 8192
    ) -> torch.Tensor:
        """Return terrain tokens ``(batch, num_tokens, perceptive_dim)``."""

        maps = self._to_cnn_input(height_map)

        if maps.shape[0] <= cnn_chunk_size:
            feat = self.cnn(maps)
        else:
            chunks = [
                self.cnn(maps[i : i + cnn_chunk_size])
                for i in range(0, maps.shape[0], cnn_chunk_size)
            ]
            feat = torch.cat(chunks, dim=0)
        feat = self.spatial_pool(feat)  # (B, C, Th, Tw)
        batch, channels, _, _ = feat.shape
        tokens = feat.view(batch, channels, self.num_tokens).transpose(1, 2)
        tokens = self.token_proj(tokens)
        if self.use_scanner_xy_pe:
            assert self.xy_pe_proj is not None
            pe = self.xy_pe_proj(self.token_robot_xy_norm.to(dtype=tokens.dtype))
            tokens = tokens + pe.unsqueeze(0)
        else:
            assert self.pos_embed is not None
            tokens = tokens + self.pos_embed
        return tokens
