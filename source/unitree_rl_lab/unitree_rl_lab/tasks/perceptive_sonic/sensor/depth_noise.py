# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
#  limitations under the License.
#
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/sensor/depth_noise.py
# Description:
#     Depth-camera transforms used by the Depth Student policy.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Depth-camera transforms used by the Depth Student policy."""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform as torch_rand_float
from torchvision.transforms import GaussianBlur


@configclass
class DepthSteroNoiseCfg:
    stero_far_distance: float = 2.0
    stero_min_distance: float = 0.12
    stero_far_noise_std: float = 0.08
    stero_near_noise_std: float = 0.02
    stero_full_block_artifacts_prob: float = 0.001
    stero_full_block_values: list[float] = [0.0, 0.25, 0.5, 1.0, 3.0]
    stero_full_block_height_mean_std: list[float] = [62, 1.5]
    stero_full_block_width_mean_std: list[float] = [3, 0.01]
    stero_half_block_spark_prob: float = 0.02
    stero_half_block_value: int = 3000


@configclass
class DepthArtifactNoiseCfg:
    artifacts_prob: float = 0.0001
    artifacts_height_mean_std: list[float] = [2, 0.5]
    artifacts_width_mean_std: list[float] = [2, 0.5]
    noise_value: float = 0.0


@configclass
class GaussianBlurNoiseCfg:
    kernel_size: int = 3
    sigma: float = 1.0


@configclass
class CropAndResizeCfg:
    crop_region: tuple[int, int, int, int] = (0, 0, 0, 0)
    resize_shape: tuple[int, int] | None = None


@configclass
class DepthNormalizationCfg:
    depth_range: tuple[float, float] = (0.0, 10.0)
    normalize: bool = True
    output_range: tuple[float, float] = (0.0, 1.0)


def _random_patches(
    image: torch.Tensor,
    probability: float,
    height_size: list[float],
    width_size: list[float],
    fill: float = 0.0,
) -> torch.Tensor:
    batch, height, width, _ = image.shape
    device = image.device
    seeds = torch_rand_float(0.0, 1.0, (batch, height * width), device=device)
    seeds = seeds.view(batch, height, width) < probability
    centers = torch.nonzero(seeds & (image[..., 0] > 0.0)).float()
    if centers.numel() == 0:
        return image

    count = centers.shape[0]
    patch_h = (
        height_size[0] + torch.randn(count, device=device) * height_size[1]
    ).clamp(0, height)
    patch_w = (width_size[0] + torch.randn(count, device=device) * width_size[1]).clamp(
        0, width
    )
    top = (centers[:, 1] - patch_h / 2).clamp(0, height)
    bottom = (centers[:, 1] + patch_h / 2).clamp(0, height)
    left = (centers[:, 2] - patch_w / 2).clamp(0, width)
    right = (centers[:, 2] + patch_w / 2).clamp(0, width)

    mask_source = torch.zeros(count, 1, 25, 25, device=device)
    mask_source[:, :, 1:24, 1:24] = 1.0
    grid = torch.empty(count, height, width, 2, device=device)
    x = torch.linspace(-1, 1, width, device=device).view(1, 1, width)
    y = torch.linspace(-1, 1, height, device=device).view(1, height, 1)
    grid[..., 0] = (x * width + width - right[:, None, None] - left[:, None, None]) / (
        right - left
    )[:, None, None]
    grid[..., 1] = (
        y * height + height - bottom[:, None, None] - top[:, None, None]
    ) / (bottom - top)[:, None, None]
    patches = F.grid_sample(
        mask_source, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    masks = image.new_zeros(batch, height, width)
    masks.index_add_(0, centers[:, 0].long(), patches[:, 0])
    masks.clamp_(0, 1)
    return image * (1 - masks[..., None]) + fill * masks[..., None]


def apply_depth_transform(
    image: torch.Tensor, cfg: object, env_ids: torch.Tensor
) -> torch.Tensor:
    """Apply one metric-domain noise or image transform to NHWC depth."""
    if isinstance(cfg, DepthSteroNoiseCfg):
        batch, height, width, _ = image.shape
        far = image > cfg.stero_far_distance
        close = image < cfg.stero_min_distance
        normal = ~(far | close)
        far_jitter = torch_rand_float(
            0.0, cfg.stero_far_noise_std, (batch, height * width), device=image.device
        )
        near_jitter = torch_rand_float(
            0.0, cfg.stero_near_noise_std, (batch, height * width), device=image.device
        )
        image += far * far_jitter.view(batch, height, width, 1)
        image += normal * near_jitter.view(batch, height, width, 1)
        full = (close.sum(dim=-3, keepdim=True) > height * 0.6) & close
        half = close & ~full
        for value in random.sample(
            cfg.stero_full_block_values, len(cfg.stero_full_block_values)
        ):
            carrier = _random_patches(
                torch.ones_like(image),
                cfg.stero_full_block_artifacts_prob,
                cfg.stero_full_block_height_mean_std,
                cfg.stero_full_block_width_mean_std,
            )
            image[full] = ((1 - carrier) * value)[full]
        spark = torch_rand_float(0.0, 1.0, (batch, height * width), device=image.device)
        spark = spark.view(batch, height, width, 1) < cfg.stero_half_block_spark_prob
        image[half] = (spark.float() * cfg.stero_half_block_value)[half]
        return image
    if isinstance(cfg, DepthArtifactNoiseCfg):
        return _random_patches(
            image,
            cfg.artifacts_prob,
            cfg.artifacts_height_mean_std,
            cfg.artifacts_width_mean_std,
            cfg.noise_value,
        )
    if isinstance(cfg, GaussianBlurNoiseCfg):
        nchw = image.permute(0, 3, 1, 2)
        return GaussianBlur(cfg.kernel_size, cfg.sigma)(nchw).permute(0, 2, 3, 1)
    if isinstance(cfg, CropAndResizeCfg):
        up, down, left, right = cfg.crop_region
        cropped = image[:, up : image.shape[1] - down, left : image.shape[2] - right]
        if cfg.resize_shape is None:
            return cropped
        resized = F.interpolate(
            cropped.permute(0, 3, 1, 2),
            size=cfg.resize_shape,
            mode="bilinear",
            align_corners=False,
        )
        return resized.permute(0, 2, 3, 1)
    if isinstance(cfg, DepthNormalizationCfg):
        low, high = cfg.depth_range
        result = image.clamp(low, high)
        if cfg.normalize:
            out_low, out_high = cfg.output_range
            result = (result - low) / (high - low)
            result = result * (out_high - out_low) + out_low
        return result
    raise TypeError(f"Unsupported depth transform: {type(cfg).__name__}")
