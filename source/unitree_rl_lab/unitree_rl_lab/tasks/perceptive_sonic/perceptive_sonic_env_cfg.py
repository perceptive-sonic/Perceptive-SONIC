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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/perceptive_sonic_env_cfg.py
# Description:
#     Perceptive SONIC teacher and depth-student environment
#     configuration.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Perceptive SONIC teacher and depth-student environment configuration."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from gear_sonic.envs.manager_env.mdp import rewards as sonic_rewards
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.envs.mdp import rewards as lab_rewards
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from unitree_rl_lab.tasks.perceptive_sonic.mdp import (
    curriculums,
)
from unitree_rl_lab.tasks.perceptive_sonic.mdp import (
    rewards as reward_terms,
)

try:
    from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
except ImportError:
    # Isaac Lab3's UniformNoiseCfg retains operation="add" and the same bounds.
    from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import unitree_rl_lab.tasks.perceptive_sonic.mdp as mdp
from unitree_rl_lab.assets.robots.unitree import (
    G1_29DOF_CAMERA_OCCLUSION_LINKS,
    PERCEPTIVE_SONIC_G1_29DOF_CFG,
    get_g1_link_prim_targets,
)

from .sensor import (
    CropAndResizeCfg,
    DepthArtifactNoiseCfg,
    DepthNormalizationCfg,
    DepthSteroNoiseCfg,
    GaussianBlurNoiseCfg,
    PerceptiveDepthCameraCfg,
)
from .terrain_cfg import TERRAIN_CFG

ROBOT_CFG = PERCEPTIVE_SONIC_G1_29DOF_CFG
_SONIC_ACTION_SCALE = mdp.sonic_interface.G1_MODEL_12_ACTION_SCALE

_DEFAULT_MOTION_LIB = mdp.sonic_interface.resolve_motion_lib_roots()

# SONIC release defaults (sonic_release.yaml).
_ACTOR_PROP_HISTORY = 10
_CRITIC_PROP_HISTORY = 1
_NUM_FUTURE_FRAMES = 10
_DT_FUTURE_REF_FRAMES = 0.1

_VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

_SONIC_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

_FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Perceptive SONIC terrains + depth camera + torso/ankle height scanners."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TERRAIN_CFG,
        # Begin curriculum at the easiest terrain row.
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # The actor receives the full 1.5 m square height scan.
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.25, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.5, 1.5]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    left_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.035, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.16, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    right_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.035, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.02, size=[0.16, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        update_period=0.02,
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )

    # Deployable depth camera with the released Student extrinsics.
    camera = PerceptiveDepthCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        mesh_prim_paths=[
            "/World/ground",
        ],
        ray_alignment="yaw",
        pattern_cfg=PinholeCameraPatternCfg(
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(89.51) / 2),
            vertical_aperture=2 * math.tan(math.radians(58.29) / 2),
            width=64,
            height=36,
        ),
        debug_vis=False,
        data_types=["distance_to_image_plane"],
        update_period=0.02,
        depth_clipping_behavior="max",
        offset=PerceptiveDepthCameraCfg.OffsetCfg(
            pos=(
                0.0487988662332928,
                0.01,
                0.4378029937970051,
            ),
            rot=(
                0.9135367613482678,
                0.004363309284746571,
                0.4067366430758002,
                0.0,
            ),
            convention="world",
        ),
        min_distance=0.1,
        # Apply metric-depth noise, blur, and crop before normalization.
        noise_pipeline={
            "stereo_noise": DepthSteroNoiseCfg(),
            "depth_artifact_noise": DepthArtifactNoiseCfg(),
            "reflection_artifact_noise": DepthArtifactNoiseCfg(noise_value=30.0),
            "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
            "crop_and_resize": CropAndResizeCfg(crop_region=(18, 0, 16, 16)),
            "depth_normalization": DepthNormalizationCfg(
                depth_range=(0.0, 2.5),
                normalize=True,
                output_range=(0.0, 1.0),
            ),
        },
        # Must cover PerceptionCfg: (num_output_frames-1)*history_skip + 1 + max_delay.
        # With T=10, skip=5, delay≤1 → need ≥47.
        data_histories={"distance_to_image_plane_noised": 47},
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """SONIC ``TrackingCommand`` with a G1 29-DoF motion library."""

    motion = mdp.TerrainAdaptiveTrackingCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        sample_start_with_episode_horizon=True,
        start_from_first_frame=True,
        rebase_rsi_xy_to_env_origin=True,
        max_num_load_motions=4096,
        terminate_on_motion_complete=True,
        reference_contact_events_manifest="auto",
        debug_vis=False,
        debug_vis_body=False,
        num_future_frames=_NUM_FUTURE_FRAMES,
        dt_future_ref_frames=_DT_FUTURE_REF_FRAMES,
        smpl_num_future_frames=_NUM_FUTURE_FRAMES,
        smpl_dt_future_ref_frames=0.02,
        cat_upper_body_poses=False,
        freeze_frame_aug=True,
        use_height_map=False,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=_VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        joint_velocity_range=(0.0, 0.0),
        anchor_body="pelvis",
        vr_3point_body=["left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link"],
        vr_3point_body_offset=[
            [0.18, -0.025, 0.0],
            [0.18, 0.025, 0.0],
            [0.0, 0.0, 0.35],
        ],
        reward_point_body=[
            "torso_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ],
        reward_point_body_offset=[
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        body_names=list(_SONIC_BODY_NAMES),
        motion_lib_cfg={
            "motion_file": _DEFAULT_MOTION_LIB,
            "smpl_motion_file": None,
            "asset": {
                "assetRoot": str(mdp.sonic_interface.GEAR_SONIC_MJCF_DIR) + "/",
                "assetFileName": "g1_29dof_rev_1_0.xml",
                "urdfFileName": "",
            },
            "extend_config": [],
            "target_fps": 50,
            "multi_thread": True,
            "filter_motion_keys": None,
            "adaptive_sampling": {
                "enable": False,
                "bin_size": 50,
                "sequence_length_agnostic": True,
                "init_num_failures": 1,
                "uniform_sampling_rate": 0.1,
                "pre_failure_sample_window": 200,
                "use_failure_rate_decay": False,
                "decay_gamma": 0.8,
                "adp_samp_failure_rate_max_over_mean": 200.0,
            },
        },
    )


@configclass
class ActionsCfg:
    """Joint targets; the Teacher runner adds its residual to SONIC actions."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=_SONIC_ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class EventCfg:
    """Domain randomization aligned with SONIC tracking/level0_4."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )
    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    randomize_rigid_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*wrist_yaw.*|torso_link"),
            "mass_distribution_params": (0.8, 2.5),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 6.0),
        params={"velocity_range": _VELOCITY_RANGE},
    )


@configclass
class ObservationsCfg:
    """Observation groups for frozen SONIC + Teacher / Student perception."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Ten-frame SONIC proprioception in term-major order."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)
        gravity_dir = ObsTerm(
            func=mdp.sonic_interface.gravity_dir,
            params={"command_name": "motion"},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        def __post_init__(self):
            self.history_length = _ACTOR_PROP_HISTORY
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class TeacherPerceptionCfg(ObsGroup):
        """Privileged height scan for Teacher (``I_t^h``)."""

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            # Encoder uses current height frame only (2-layer CNN); no scan history.
            self.history_length = 1
            # Height CNN needs (B, T, N) with T=1; default flatten would yield (B, N).
            self.flatten_history_dim = False
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PerceptionCfg(ObsGroup):
        """Depth image history for deployable Perception / Student."""

        depth_image = ObsTerm(
            func=mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 10,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class MotionRefG1Cfg(ObsGroup):
        """G1 tokenizer motion reference for frozen SONIC encoder (body-frame ori)."""

        command_multi_future_nonflat = ObsTerm(
            func=mdp.sonic_interface.command_multi_future,
            params={"command_name": "motion", "non_flatten": True},
        )
        motion_anchor_ori_b_mf_nonflat = ObsTerm(
            func=mdp.sonic_interface.motion_anchor_ori_b_mf,
            params={"command_name": "motion", "non_flatten": True},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged critic observations (SONIC privileged_mf_hist + height map)."""

        command_multi_future = ObsTerm(
            func=mdp.sonic_interface.command_multi_future,
            params={"command_name": "motion"},
        )
        motion_anchor_pos_b = ObsTerm(
            func=mdp.sonic_interface.motion_anchor_pos_b,
            # XY only: absolute motion Z is not a valid target on mismatched terrains.
            params={"command_name": "motion", "mask_out_z": True},
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.sonic_interface.motion_anchor_ori_b,
            params={"command_name": "motion"},
        )
        body_pos = ObsTerm(
            func=mdp.sonic_interface.robot_body_pos_b, params={"command_name": "motion"}
        )
        body_ori = ObsTerm(
            func=mdp.sonic_interface.robot_body_ori_b, params={"command_name": "motion"}
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        gravity_dir = ObsTerm(
            func=mdp.sonic_interface.gravity_dir,
            params={"command_name": "motion"},
        )
        # Privileged local height map (same scanner as Teacher). Group history_length
        # applies → flattened ``T·N`` into the critic MLP (asymmetric value info).
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )

        def __post_init__(self):
            self.history_length = _CRITIC_PROP_HISTORY
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class FootXyScannerCfg(ObsGroup):
        """Foot positions and base planar velocity for the two terrain queries."""

        foot_xy_scanner = ObsTerm(
            func=mdp.foot_xy_in_torso_yaw_frame,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=list(_FOOT_BODY_NAMES), preserve_order=True
                ),
                "torso_cfg": SceneEntityCfg(
                    "robot", body_names=["torso_link"], preserve_order=True
                ),
            },
        )
        base_lin_vel_xy_ang_vel_z = ObsTerm(func=mdp.base_lin_vel_xy_ang_vel_z)

        def __post_init__(self):
            # Same T as proprio so foot-query hist aligns with control rate.
            self.history_length = _ACTOR_PROP_HISTORY
            self.flatten_history_dim = False
            self.enable_corruption = False
            self.concatenate_terms = True

    # Shared proprio definition; two env observation keys for actor / perceptive encoder.
    policy: PolicyCfg = PolicyCfg()
    proprio_seq: PolicyCfg = PolicyCfg()
    teacher_perception: TeacherPerceptionCfg = TeacherPerceptionCfg()
    perception: PerceptionCfg = PerceptionCfg()
    # Privileged FootQ query hist (foot XY + base vx/vy/yaw-rate).
    foot_xy_scanner: FootXyScannerCfg = FootXyScannerCfg()
    motion_ref: MotionRefG1Cfg = MotionRefG1Cfg()
    critic: CriticCfg = CriticCfg()


@configclass
class CurriculumCfg:
    """Terrain progression and logging."""

    terrain_levels = CurrTerm(func=curriculums.terrain_levels_motion_horizon, params={})
    terrain_easy_replay = None
    r3a_gates = CurrTerm(func=curriculums.r3a_curriculum_gate_log, params={})


@configclass
class TerminationsCfg:
    """Episode completion and fall conditions."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    motion_time_out = DoneTerm(
        func=mdp.motion_completed,
        params={"command_name": "motion"},
        time_out=True,
    )
    anchor_pos_xy_persistent_drift = None
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "motion",
            "threshold": 0.6,
        },
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.8},
    )
    persistent_path_no_progress = DoneTerm(
        func=mdp.PersistentPathNoProgress,
        params={
            "command_name": "motion",
            "window_seconds": 2.0,
            "window_progress_threshold": 0.50,
            "persistence_seconds": 0.75,
            "min_window_reference_displacement": 0.20,
        },
    )


@configclass
class RewardsCfg:
    """Teacher PPO rewards."""

    foot_stance_support: RewTerm | None = RewTerm(
        func=reward_terms.foot_sidecar_stance_support_reward,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "force_threshold": 15.0,
            "sole_z_offset": -0.035,
            "command_name": "motion",
            "support_eps": 0.02,
            "force_soft_scale": 5.0,
        },
    )

    track_sonic_anchor_pos_xy: RewTerm | None = RewTerm(
        func=reward_terms.track_sonic_anchor_pos_xy_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "std_xy": 0.3,
            "maha_coef": 1.0,
        },
    )

    track_sonic_anchor_rel_z: RewTerm | None = RewTerm(
        func=reward_terms.track_sonic_anchor_rel_z_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "std_z": 0.5,
            "maha_coef": 1.0,
        },
    )

    track_sonic_anchor_lin_vel_xy: RewTerm | None = RewTerm(
        func=reward_terms.track_sonic_anchor_lin_vel_xy,
        weight=1.0,
        params={
            "command_name": "motion",
            "std_v": 1.0,
            "maha_coef": 1.0,
        },
    )

    track_sonic_anchor_ori: RewTerm | None = RewTerm(
        func=reward_terms.track_sonic_anchor_ori_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "std": 0.4,
            "maha_coef": 1.0,
        },
    )

    track_sonic_upper_pos: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_pos_gaussian,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": [
                "pelvis",
                "torso_link",
                "left_shoulder_roll_link",
                "left_elbow_link",
                "left_wrist_yaw_link",
                "right_shoulder_roll_link",
                "right_elbow_link",
                "right_wrist_yaw_link",
            ],
            "std": 0.3,
            "maha_coef": 1.0,
        },
    )

    track_sonic_upper_ori: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_ori_gaussian,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": [
                "pelvis",
                "torso_link",
                "left_shoulder_roll_link",
                "left_elbow_link",
                "left_wrist_yaw_link",
                "right_shoulder_roll_link",
                "right_elbow_link",
                "right_wrist_yaw_link",
            ],
            "std": 0.4,
            "maha_coef": 1.0,
        },
    )

    track_sonic_upper_lin_vel: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_lin_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": [
                "pelvis",
                "torso_link",
                "left_shoulder_roll_link",
                "left_elbow_link",
                "left_wrist_yaw_link",
                "right_shoulder_roll_link",
                "right_elbow_link",
                "right_wrist_yaw_link",
            ],
            "std": 1.0,
            "maha_coef": 1.0,
        },
    )

    track_sonic_upper_ang_vel: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_ang_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": [
                "pelvis",
                "torso_link",
                "left_shoulder_roll_link",
                "left_elbow_link",
                "left_wrist_yaw_link",
                "right_shoulder_roll_link",
                "right_elbow_link",
                "right_wrist_yaw_link",
            ],
            "std": 3.14,
            "maha_coef": 1.0,
        },
    )

    track_sonic_lower_pos: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_pos_gaussian_lower_level_deadzone,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": [
                "left_hip_roll_link",
                "left_knee_link",
                "right_hip_roll_link",
                "right_knee_link",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            ],
            "std": 0.45,
            "dead_lo": 0.02,
            "dead_hi": 0.1,
            "maha_coef": 1.0,
        },
    )

    track_sonic_lower_ori: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_ori_gaussian_lower_level_deadzone,
        weight=1.0,
        params={
            "command_name": "motion",
            "body_names": [
                "left_hip_roll_link",
                "left_knee_link",
                "right_hip_roll_link",
                "right_knee_link",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            ],
            "std": 0.5,
            "dead_lo": 0.1,
            "dead_hi": 0.3,
            "maha_coef": 1.0,
        },
    )

    track_sonic_lower_lin_vel: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_lin_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": [
                "left_hip_roll_link",
                "left_knee_link",
                "right_hip_roll_link",
                "right_knee_link",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            ],
            "std": 1.5,
            "maha_coef": 1.0,
        },
    )

    track_sonic_lower_ang_vel: RewTerm | None = RewTerm(
        func=reward_terms.track_relative_body_ang_vel_gaussian,
        weight=0.5,
        params={
            "command_name": "motion",
            "body_names": [
                "left_hip_roll_link",
                "left_knee_link",
                "right_hip_roll_link",
                "right_knee_link",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            ],
            "std": 3.925,
            "maha_coef": 1.0,
        },
    )

    action_rate_l2: RewTerm | None = RewTerm(
        func=lab_rewards.action_rate_l2,
        weight=-0.05,
        params={},
    )

    residual_rate_low_ref_vel_xy: RewTerm | None = RewTerm(
        func=reward_terms.meta_action_rate_on_low_ref_lin_vel_xy_l2,
        weight=-3.0,
        params={
            "command_name": "motion",
            "max_ref_lin_vel_xy": 0.1,
        },
    )

    joint_limit: RewTerm | None = RewTerm(
        func=lab_rewards.joint_pos_limits,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
        },
    )

    undesired_contacts: RewTerm | None = RewTerm(
        func=lab_rewards.undesired_contacts,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names="^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$).+$",
            ),
            "threshold": 20.0,
        },
    )

    anti_shake_ang_vel: RewTerm | None = RewTerm(
        func=sonic_rewards.anti_shake_ang_vel_l2,
        weight=-0.005,
        params={
            "command_name": "motion",
            "threshold": 1.5,
            "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link", "head_link"],
        },
    )

    feet_acc: RewTerm | None = RewTerm(
        func=reward_terms.joint_acc_l2_level_soft,
        weight=-2.5e-06,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle.*"]),
            "cost_atten_alpha": 0.75,
        },
    )

    foot_stumble: RewTerm | None = RewTerm(
        func=reward_terms.foot_stumble_penalty,
        weight=-15.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "ratio": 3.0,
            "min_xy_force": 1.0,
        },
    )

    unsupported_touchdown: RewTerm | None = RewTerm(
        func=reward_terms.foot_unsupported_touchdown_binary_penalty,
        weight=-5.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "force_threshold": 15.0,
            "sole_z_offset": -0.035,
            "support_eps": 0.02,
            "min_support": 0.9,
            "min_air_time": 0.08,
            "disable_terrain_type_names": ["rough", "rough_pyramid_slope"],
        },
    )

    foot_edge_margin: RewTerm | None = None

    illegal_out_of_window: RewTerm | None = RewTerm(
        func=reward_terms.illegal_out_of_window_penalty,
        weight=-3.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )

    contact_duration_shortfall: RewTerm | None = RewTerm(
        func=reward_terms.contact_duration_shortfall_penalty,
        weight=-6.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )

    extra_contact_rising_edge: RewTerm | None = RewTerm(
        func=reward_terms.extra_contact_rising_edge_penalty,
        weight=-12.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "force_threshold": 15.0,
            "force_soft_scale": 5.0,
            "min_duration_frac": 0.7,
            "debounce_on_steps": 2,
            "debounce_off_steps": 2,
            "use_event_trace": False,
        },
    )

    foot_slip: RewTerm | None = RewTerm(
        func=reward_terms.foot_slip_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "force_threshold": 15.0,
            "sigma_s": 0.25,
            "max_penalty": 1.0,
        },
    )

    is_terminated: RewTerm | None = RewTerm(
        func=reward_terms.is_terminated,
        weight=-30.0,
        params={},
    )

    foot_ref_stance_gate: RewTerm | None = RewTerm(
        func=reward_terms.foot_ref_stance_gate,
        weight=1e-06,
        params={
            "command_name": "motion",
        },
    )

    foot_swept_clearance_gaussian: RewTerm | None = RewTerm(
        func=reward_terms.foot_swept_clearance_penalty,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "command_name": "motion",
            "force_threshold": 15.0,
            "sole_z_offset": -0.035,
            "lookahead_frames": 4,
            "target_clearance": 0.02,
            "clearance_std": 0.06,
            "disable_terrain_type_names": [
                "flat",
                "rough",
                "rough_pyramid_slope",
                "long_slope_course",
            ],
        },
    )


@configclass
class PerceptiveSonicTeacherEnvCfg(ManagerBasedRLEnvCfg):
    """Privileged terrain policy environment."""

    enable_depth_camera: bool = False

    scene: SceneCfg = SceneCfg(num_envs=8192, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    isaaclab_to_mujoco_mapping: dict = mdp.sonic_interface.G1_ISAACLAB_TO_MUJOCO_MAPPING

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        if hasattr(self.sim, "physx"):
            self.sim.physx.gpu_collision_stack_size = 2**28
            self.sim.physx.gpu_max_rigid_patch_count = 2**19
            self.sim.physx.gpu_found_lost_pairs_capacity = 2**24
            self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**25
        else:
            from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

            # ManagerBasedRLEnv calls four 5ms steps per action. Keep substeps=1
            # so the existing 30Hz camera clock can sample between policy ticks.
            self.sim.physics = NewtonCfg(
                solver_cfg=MJWarpSolverCfg(
                    njmax=500,
                    nconmax=128,
                    cone="pyramidal",
                    integrator="implicitfast",
                    use_mujoco_contacts=True,
                ),
                num_substeps=1,
            )

        self.viewer = ViewerCfg(
            eye=(3.5, 3.5, 2.5),
            lookat=(0.0, 0.0, 0.8),
            origin_type="asset_root",
            env_index=0,
            asset_name="robot",
        )

        if not getattr(self, "enable_depth_camera", False):
            self.scene.camera = None
            self.observations.perception = None
        else:
            self.scene.camera.mesh_prim_paths.extend(
                get_g1_link_prim_targets(G1_29DOF_CAMERA_OCCLUSION_LINKS)
            )
            self.scene.camera.update_period = self.decimation * self.sim.dt

        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.left_height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.right_height_scanner.update_period = self.decimation * self.sim.dt

        self.scene.terrain.num_envs = self.scene.num_envs


@configclass
class PerceptiveSonicStudentEnvCfg(PerceptiveSonicTeacherEnvCfg):
    enable_depth_camera: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.enable_depth_camera = True
        self.scene.num_envs = 4096
        self.scene.terrain.num_envs = 4096
        for name in self.rewards.__dataclass_fields__:
            setattr(self.rewards, name, None)
        self.observations.critic = None
        self.curriculum.r3a_gates = None
        self.curriculum.terrain_easy_replay = None
        self.commands.motion.reference_contact_events_manifest = None
        self._student_depth_independent_sense = False
        self.scene.lazy_sensor_update = True
        self.scene.camera.update_period = 2 * self.decimation * self.sim.dt
        self.scene.camera.data_histories = {"distance_to_image_plane_noised": 32}
        depth = self.observations.perception.depth_image
        depth.func = mdp.delayed_visualizable_image
        depth.params.update(history_skip_frames=3, num_output_frames=10)
