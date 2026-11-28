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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/utils/path_progress.py
# Description:
#     Tensor operations for reference-path projection and progress.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Tensor operations for reference-path projection and progress."""

from __future__ import annotations

import torch


def project_xy_onto_path(
    robot_xy: torch.Tensor,
    path: torch.Tensor,
    cumulative_length: torch.Tensor,
    num_points: torch.Tensor,
    *,
    center_s: torch.Tensor | None = None,
    band_s: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return projected arclength and lateral distance on a batched polyline."""
    p0 = path[:, :-1, :]
    p1 = path[:, 1:, :]
    segment = p1 - p0
    segment_length_squared = (segment * segment).sum(dim=-1).clamp(min=1.0e-8)
    relative = robot_xy.unsqueeze(1) - p0
    fraction = (relative * segment).sum(dim=-1) / segment_length_squared
    fraction = fraction.clamp(0.0, 1.0)
    closest = p0 + fraction.unsqueeze(-1) * segment
    distance = torch.linalg.norm(robot_xy.unsqueeze(1) - closest, dim=-1)

    segment_index = torch.arange(path.shape[1] - 1, device=path.device).unsqueeze(0)
    valid = segment_index < (num_points.unsqueeze(1) - 1).clamp(min=0)
    if center_s is not None and band_s is not None:
        center = center_s.to(device=path.device, dtype=path.dtype).reshape(-1, 1)
        band = torch.as_tensor(band_s, device=path.device, dtype=path.dtype)
        if band.ndim == 0:
            band = band.expand(path.shape[0]).reshape(-1, 1)
        else:
            band = band.to(device=path.device, dtype=path.dtype).reshape(-1, 1)
        band = band.clamp(min=0.0)
        start_s = cumulative_length[:, :-1]
        end_s = cumulative_length[:, 1:]
        in_band = (end_s >= center - band) & (start_s <= center + band)
        has_band = (valid & in_band).any(dim=-1, keepdim=True)
        valid = torch.where(has_band, valid & in_band, valid)
    distance = torch.where(valid, distance, torch.full_like(distance, 1.0e6))

    best = distance.argmin(dim=-1)
    lateral_distance = distance.gather(1, best.unsqueeze(1)).squeeze(1)
    best_fraction = fraction.gather(1, best.unsqueeze(1)).squeeze(1)
    start_s = cumulative_length[:, :-1].gather(1, best.unsqueeze(1)).squeeze(1)
    segment_length = (
        torch.linalg.norm(segment, dim=-1).gather(1, best.unsqueeze(1)).squeeze(1)
    )
    projected_s = start_s + best_fraction * segment_length

    single = num_points <= 1
    if bool(single.any()):
        lateral_distance = torch.where(
            single,
            torch.linalg.norm(robot_xy - path[:, 0, :], dim=-1),
            lateral_distance,
        )
        projected_s = torch.where(single, torch.zeros_like(projected_s), projected_s)
    return projected_s, lateral_distance


def reference_arclength_at_time(
    time_steps: torch.Tensor,
    relative_frames: torch.Tensor,
    num_points: torch.Tensor,
    cumulative_length: torch.Tensor,
) -> torch.Tensor:
    """Return reference arclength at each environment's current motion frame."""
    index = torch.searchsorted(
        relative_frames.contiguous(), time_steps.unsqueeze(1).contiguous()
    ).squeeze(1)
    index = index.clamp(min=0, max=relative_frames.shape[1] - 1)
    too_far = relative_frames.gather(1, index.unsqueeze(1)).squeeze(1) > time_steps
    index = torch.where(too_far, (index - 1).clamp(min=0), index)
    index = torch.minimum(index, (num_points - 1).clamp(min=0))
    return cumulative_length.gather(1, index.unsqueeze(1)).squeeze(1)
