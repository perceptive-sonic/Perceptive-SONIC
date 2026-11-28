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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/sensor/depth_camera.py
# Description:
#     Ray-cast depth camera with per-environment meshes and frame history.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Ray-cast depth camera with per-environment meshes and frame history."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCameraCfg
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster import MultiMeshRayCaster
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster_camera import (
    MultiMeshRayCasterCamera,
)
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils

from .depth_noise import apply_depth_transform


@wp.kernel(enable_backward=False)
def _cast_depth(
    mesh_ids: wp.array(dtype=wp.uint64, ndim=2),
    inverse_mesh_poses: wp.array(dtype=wp.transform, ndim=2),
    environment_ids: wp.array(dtype=wp.int32),
    starts: wp.array(dtype=wp.vec3, ndim=2),
    directions: wp.array(dtype=wp.vec3, ndim=2),
    distances: wp.array(dtype=wp.float32, ndim=2),
    maximum: float,
    minimum: float,
):
    local_env, ray = wp.tid()
    env = environment_ids[local_env]
    start = starts[local_env, ray]
    direction = directions[local_env, ray]
    closest = maximum
    for mesh in range(mesh_ids.shape[1]):
        pose = inverse_mesh_poses[env, mesh]
        query = wp.mesh_query_ray(
            mesh_ids[env, mesh],
            wp.transform_point(pose, start),
            wp.transform_vector(pose, direction),
            maximum,
        )
        if query.result and minimum < query.t and query.t < closest:
            closest = query.t
    if closest < maximum:
        distances[local_env, ray] = closest


class PerceptiveDepthCamera(MultiMeshRayCasterCamera):
    """Camera output keys match the depth observations in the released policy."""

    cfg: PerceptiveDepthCameraCfg

    def _initialize_impl(self):
        super()._initialize_impl()
        self._history = {}
        self._history_head = {}
        self._history_count = {}
        for data_type in self.cfg.data_types:
            key = f"{data_type}_noised"
            self._data.output[key] = self._process(self._data.output[data_type])
        for key, length in self.cfg.data_histories.items():
            sample = self._data.output[key]
            self._history[key] = sample.new_zeros(
                (self._num_envs, length, *sample.shape[1:])
            )
            self._history_head[key] = torch.full(
                (self._num_envs,), -1, device=self.device, dtype=torch.long
            )
            self._history_count[key] = torch.zeros(
                self._num_envs, device=self.device, dtype=torch.long
            )
            self._data.output[f"{key}_history"] = self._history[key].clone()

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        ids = (
            self._ALL_INDICES
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        for key in self._history:
            self._history_head[key][ids] = -1
            self._history_count[key][ids] = 0

    def _process(self, image: torch.Tensor) -> torch.Tensor:
        output = image.clone()
        for cfg in self.cfg.noise_pipeline.values():
            output = apply_depth_transform(output, cfg, self._ALL_INDICES)
        return output

    def _append_history(self, key: str, ids: torch.Tensor):
        history = self._history[key]
        head = self._history_head[key]
        count = self._history_count[key]
        value = self._data.output[key][ids]
        first = count[ids] == 0
        if bool(first.any()):
            history[ids[first]] = value[first, None]
        head[ids] = (head[ids] + 1) % history.shape[1]
        history[ids, head[ids]] = value
        count[ids] += 1
        offsets = torch.arange(history.shape[1], device=self.device)
        chronological = (head[ids, None] + 1 + offsets) % history.shape[1]
        self._data.output[f"{key}_history"][ids] = history[ids[:, None], chronological]

    def _update_buffers_impl(self, env_ids: Sequence[int] | torch.Tensor | None):
        ids = (
            self._ALL_INDICES
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        self._update_ray_infos(ids)
        self._frame[ids] += 1

        mesh_offset = 0
        for view, target in zip(self._mesh_views, self._raycast_targets_cfg):
            count = self._num_meshes_per_env[target.prim_expr]
            if target.track_mesh_transforms:
                position, orientation = obtain_world_pose_from_view(view, None)
                position = position.squeeze(0) if position.ndim == 3 else position
                orientation = (
                    orientation.squeeze(0) if orientation.ndim == 3 else orientation
                )
                if target.prim_expr in MultiMeshRayCaster.mesh_offsets:
                    pos_offset, ori_offset = MultiMeshRayCaster.mesh_offsets[
                        target.prim_expr
                    ]
                    position = position - pos_offset
                    orientation = math_utils.quat_mul(
                        ori_offset.expand_as(orientation), orientation
                    )
                if view.count != 1:
                    position = position.view(self._num_envs, count, 3)
                    orientation = orientation.view(self._num_envs, count, 4)
                self._mesh_positions_w[:, mesh_offset : mesh_offset + count] = position
                self._mesh_orientations_w[:, mesh_offset : mesh_offset + count] = (
                    orientation
                )
            mesh_offset += count

        inverse_quat = math_utils.quat_inv(self._mesh_orientations_w)
        inverse_pos = math_utils.quat_apply(inverse_quat, -self._mesh_positions_w)
        inverse_pose = torch.cat(
            (inverse_pos, math_utils.convert_quat(inverse_quat, to="xyzw")), dim=-1
        ).contiguous()
        depth = torch.full((len(ids), self.num_rays), float("inf"), device=self.device)
        starts = self._ray_starts_w[ids].contiguous()
        directions = self._ray_directions_w[ids].contiguous()
        wp.launch(
            _cast_depth,
            dim=(len(ids), self.num_rays),
            inputs=[
                self._mesh_ids_wp,
                wp.from_torch(inverse_pose, dtype=wp.transform),
                wp.from_torch(ids.to(torch.int32).contiguous(), dtype=wp.int32),
                wp.from_torch(starts, dtype=wp.vec3),
                wp.from_torch(directions, dtype=wp.vec3),
                wp.from_torch(depth, dtype=wp.float32),
                self.cfg.max_distance * 2,
                self.cfg.min_distance,
            ],
            device=self.device,
        )
        self.ray_hits_w[ids] = starts + directions * depth[..., None]
        projected = math_utils.quat_apply(
            math_utils.quat_inv(self._data.quat_w_world[ids]).repeat(1, self.num_rays),
            depth[..., None] * directions,
        )[..., 0]
        if self.cfg.depth_clipping_behavior == "max":
            projected = projected.clamp(max=self.cfg.max_distance)
            projected = torch.nan_to_num(projected, nan=self.cfg.max_distance)
        elif self.cfg.depth_clipping_behavior == "zero":
            projected = torch.where(projected > self.cfg.max_distance, 0.0, projected)
            projected = torch.nan_to_num(projected, nan=0.0)
        self._data.output["distance_to_image_plane"][ids] = projected.view(
            -1, *self.image_shape, 1
        )
        self._data.output["distance_to_image_plane_noised"][ids] = self._process(
            self._data.output["distance_to_image_plane"][ids]
        )
        for key in self.cfg.data_histories:
            self._append_history(key, ids)


@configclass
class PerceptiveDepthCameraCfg(MultiMeshRayCasterCameraCfg):
    class_type: type = PerceptiveDepthCamera
    min_distance: float = 0.1
    noise_pipeline: dict[str, object] = {}
    data_histories: dict[str, int] = {}
