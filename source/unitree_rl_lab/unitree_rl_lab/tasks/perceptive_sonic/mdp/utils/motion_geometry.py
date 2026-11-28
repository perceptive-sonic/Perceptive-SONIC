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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/utils/motion_geometry.py
# Description:
#     Reference-frame and path geometry helpers.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Reference-frame and path geometry helpers."""

from __future__ import annotations

import torch
from gear_sonic.envs.manager_env.mdp.commands import TrackingCommand
from gear_sonic.trl.utils.torch_transform import get_heading_q
from isaaclab.utils.math import quat_apply, quat_inv, quat_mul


def body_pos_relative_robot_anchored(command: TrackingCommand) -> torch.Tensor:
    """Reference body positions anchored at the **robot** root (xy+z).

    Differs from ``command.body_pos_relative_w``, which replaces only XY with the
    robot root and keeps the motion's absolute Z (floats when terrains mismatch).
    """
    n_bodies = len(command.cfg.body_names)
    robot_anchor = command.robot_anchor_pos_w[:, None, :].repeat(1, n_bodies, 1)
    ref_anchor = command.anchor_pos_w[:, None, :].repeat(1, n_bodies, 1)
    robot_quat = command.robot_anchor_quat_w[:, None, :].repeat(1, n_bodies, 1)
    ref_quat = command.anchor_quat_w[:, None, :].repeat(1, n_bodies, 1)

    delta_ori_w = get_heading_q(quat_mul(robot_quat, quat_inv(ref_quat)))
    return robot_anchor + quat_apply(delta_ori_w, command.body_pos_w - ref_anchor)


def _yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate XY by yaw. ``xy`` [..., 2], ``yaw`` broadcastable to ``xy[..., 0]``."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    return torch.stack(
        [c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], dim=-1
    )


def sample_episode_horizon_start_frames(
    totals: torch.Tensor,
    horizon: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Discrete RSI starts: long clips ``U{0,...,T-H}``, short clips ``0``.

    Args:
        totals: per-env clip lengths in frames ``T_clip``.
        horizon: episode horizon in frames ``H`` (usually ``episode_length_s / dt``).

    Returns:
        Start frame indices with the same shape as ``totals``. When
        ``T_clip <= H`` the start is always 0 so the full clip plays; when
        ``T_clip > H`` the start is uniform over ``{0, 1, ..., T_clip - H}`` so
        the episode window ``[t0, t0+H]`` stays inside the clip.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    totals_i = totals.to(dtype=torch.long)
    max_start = (totals_i - int(horizon)).clamp(min=0)
    u = torch.rand(
        totals_i.shape,
        device=totals_i.device,
        dtype=torch.float32,
        generator=generator,
    )
    return torch.floor(u * (max_start.to(dtype=torch.float32) + 1.0)).to(
        dtype=torch.int32
    )
