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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/observations.py
# Description:
#     Proprioceptive foot-query observations.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Proprioceptive foot-query observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class delayed_visualizable_image(ManagerTermBase):
    """Read evenly spaced depth-history frames with an episode-level delay."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self.sensor = env.scene.sensors[params["sensor_cfg"].name]
        self.data_type = params["data_type"]
        self.skip = max(int(params.get("history_skip_frames", 1)), 1)
        self.count = max(int(params.get("num_output_frames", 1)), 1)
        self.delay_range = params.get("delayed_frame_ranges", (0, 0))
        self.delay_distribution = params.get("delayed_frame_distribution", "uniform")
        self.delay = torch.zeros(env.num_envs, device=env.device)
        sample = self.sensor.data.output[self.data_type]
        if sample.ndim != 5 or sample.shape[-1] != 1:
            raise ValueError(
                f"Expected NTHW1 camera history, got {tuple(sample.shape)}"
            )
        self.history_length = sample.shape[1]
        needed = (self.count - 1) * self.skip + 1 + self.delay_range[1]
        if needed > self.history_length:
            raise ValueError(
                f"Depth history needs {needed} frames, got {self.history_length}"
            )
        self.offsets = (
            torch.arange(self.count - 1, -1, -1, device=env.device) * self.skip
        )

    def reset(self, env_ids: torch.Tensor | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self.delay[ids] = _randomize_prop_by_op(
            self.delay[ids].unsqueeze(-1),
            self.delay_range,
            None,
            slice(None),
            operation="abs",
            distribution=self.delay_distribution,
        ).squeeze(-1)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        data_type: str,
        sensor_cfg: SceneEntityCfg,
        history_skip_frames: int = 1,
        num_output_frames: int = 1,
        delayed_frame_ranges: tuple[int, int] = (0, 0),
        delayed_frame_distribution: str = "uniform",
        debug_vis: bool = False,
        scale_up_vis: int = 5,
    ) -> torch.Tensor:
        history = self.sensor.data.output[self.data_type][..., 0]
        indices = self.history_length - 1 - self.offsets[None] - self.delay[:, None]
        indices = indices.long()
        if bool((indices < 0).any()) or bool((indices >= self.history_length).any()):
            raise IndexError("Depth history delay exceeds the available frames")
        batch = torch.arange(history.shape[0], device=history.device)[:, None]
        result = history[batch, indices]
        if debug_vis:
            import cv2

            image = result[0, -1].detach().cpu().numpy()
            cv2.imshow(
                "depth", cv2.resize(image, None, fx=scale_up_vis, fy=scale_up_vis)
            )
            cv2.waitKey(1)
        return result


def foot_xy_in_torso_yaw_frame(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot",
        body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        preserve_order=True,
    ),
    torso_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["torso_link"], preserve_order=True
    ),
) -> torch.Tensor:
    """Left/right foot XY in the **robot / torso yaw** frame.

    - origin = torso link XY
    - axes = yaw-aligned forward / lateral (same yaw as height RayCaster)
    - With the default 1.5×1.5 m @ 0.1 m torso height map (scanner offset
      ``(+0.25, 0)``), the map covers approximately
      ``x ∈ [-0.50, 1.0]``, ``y ∈ [-0.75, 0.75]`` in this frame.

    Returns ``(num_envs, 4)`` as ``[L_x, L_y, R_x, R_y]`` in metres.
    """
    try:
        from isaaclab.utils.math import quat_apply_inverse, yaw_quat
    except ImportError:  # pragma: no cover
        from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
        from isaaclab.utils.math import yaw_quat

    asset: Articulation = env.scene[asset_cfg.name]
    # Direct callers (eval hooks) may pass unresolved SceneEntityCfg defaults.
    if asset_cfg.body_ids == slice(None):
        names = asset_cfg.body_names or [
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ]
        foot_ids, _ = asset.find_bodies(list(names), preserve_order=True)
    else:
        foot_ids = asset_cfg.body_ids
    if torso_cfg.body_ids == slice(None):
        names = torso_cfg.body_names or ["torso_link"]
        torso_ids, _ = asset.find_bodies(list(names), preserve_order=True)
    else:
        torso_ids = torso_cfg.body_ids
    if len(foot_ids) != 2:
        raise ValueError("foot_xy_in_torso_yaw_frame expects exactly two foot bodies")
    if len(torso_ids) != 1:
        raise ValueError("foot_xy_in_torso_yaw_frame expects exactly one torso body")

    torso_pos_xy = asset.data.body_pos_w[:, int(torso_ids[0]), :2]
    heading = yaw_quat(asset.data.body_quat_w[:, int(torso_ids[0])])
    foot_pos_xy = asset.data.body_pos_w[:, foot_ids, :2]

    delta_w = foot_pos_xy - torso_pos_xy.unsqueeze(1)
    delta_w3 = foot_pos_xy.new_zeros(delta_w.shape[0], 2, 3)
    delta_w3[..., :2] = delta_w
    heading_exp = heading[:, None, :].expand(-1, 2, -1)
    delta_robot = quat_apply_inverse(
        heading_exp.reshape(-1, 4), delta_w3.reshape(-1, 3)
    )
    xy = delta_robot.view(delta_w.shape[0], 2, 3)[..., :2]
    return xy.reshape(xy.shape[0], 4)


def base_lin_vel_xy_ang_vel_z(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Privileged base motion for FootQ: ``(v_x, v_y, ω_z)`` in root body frame.

    Returns ``(num_envs, 3)``. Shared by L/R foot queries (same robot motion
    context concatenated onto each foot's XY history).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.cat(
        (asset.data.root_lin_vel_b[:, :2], asset.data.root_ang_vel_b[:, 2:3]),
        dim=-1,
    )
