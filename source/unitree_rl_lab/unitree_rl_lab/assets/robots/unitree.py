# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""G1 robot asset and depth self-occlusion targets for Perceptive SONIC."""

import copy
import os
import tempfile
from pathlib import Path

from gear_sonic.envs.manager_env.robots.g1 import G1_CYLINDER_MODEL_12_DEX_CFG
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg
from isaaclab.utils import configclass


def _gear_sonic_package_dir() -> Path:
    import gear_sonic

    imported = Path(gear_sonic.__file__).resolve().parent
    root = os.environ.get("GEAR_SONIC_ROOT")
    if root:
        expected = (Path(root).expanduser().resolve() / "gear_sonic").resolve()
        if imported != expected:
            raise RuntimeError(
                f"GEAR_SONIC_ROOT={expected}, but Python imported {imported}. "
                "Source scripts/activate_perceptive_sonic_env.sh before launching."
            )
    return imported


def _no_dex_urdf(package_dir: Path) -> Path:
    mesh_dir = package_dir / "data/assets/robot_description/meshes/g1"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"GEAR-SONIC G1 meshes not found: {mesh_dir}")
    template = Path(__file__).with_name("sonic_g1_nodex.urdf").read_text()
    mesh_prefix = "package://unitree_description/meshes/g1/"
    if mesh_prefix not in template:
        raise ValueError("The bundled G1 URDF has no expected mesh references")
    generated = Path(tempfile.gettempdir()) / f"perceptive_sonic_g1_{os.getpid()}.urdf"
    generated.write_text(template.replace(mesh_prefix, f"file://{mesh_dir}/"))
    return generated


@configclass
class UnitreeArticulationCfg(ArticulationCfg):
    """Articulation configuration with the Unitree SDK joint order."""

    joint_sdk_names: list[str] = None


G1_JOINT_SDK_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

_sonic_robot = copy.deepcopy(G1_CYLINDER_MODEL_12_DEX_CFG)
_sonic_robot.spawn.asset_path = str(_no_dex_urdf(_gear_sonic_package_dir()))
PERCEPTIVE_SONIC_G1_29DOF_CFG = UnitreeArticulationCfg(
    spawn=_sonic_robot.spawn,
    init_state=_sonic_robot.init_state,
    actuators=_sonic_robot.actuators,
    soft_joint_pos_limit_factor=_sonic_robot.soft_joint_pos_limit_factor,
    joint_sdk_names=list(G1_JOINT_SDK_NAMES),
)

G1_29DOF_CAMERA_OCCLUSION_LINKS = [
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
    "waist_yaw_link",
    "waist_roll_link",
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
]


def get_g1_link_prim_targets(
    links: list[str],
    prefix: str = "/World/envs/env_.*/Robot/",
    suffix: str = "/visuals",
    is_shared: bool = True,
    **kwargs,
) -> list[MultiMeshRayCasterCfg.RaycastTargetCfg]:
    """Build robot mesh targets for depth self-occlusion."""
    return [
        MultiMeshRayCasterCfg.RaycastTargetCfg(
            prim_expr=f"{prefix}{link}{suffix}", is_shared=is_shared, **kwargs
        )
        for link in links
    ]
