#!/usr/bin/env python3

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
# File: - scripts/perceptive_sonic/record_videos.py
# Description:
#     Record released policies on bundled PICO or G1 motion examples.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Record released policies on bundled PICO or G1 motion examples."""

from __future__ import annotations

import argparse
import copy
import json
import os
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "data/example_motions"
PICO_KEY = "pico_vr_example"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--policy", choices=("teacher", "student"), default="teacher")
parser.add_argument(
    "--motion-source",
    choices=("pico_vr_example", "G1_motions"),
    default="pico_vr_example",
)
parser.add_argument(
    "--motion-key",
    help="Select one motion key; required for a local G1 motion library",
)
parser.add_argument(
    "--motion-dir",
    type=Path,
    help="G1 motion-library directory for a selected --motion-key",
)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--output-dir", type=Path)
parser.add_argument("--terrain-level", type=int, default=5)
parser.add_argument("--terrain-name", default="inverse_pyramid_stairs")
parser.add_argument(
    "--max-steps", type=int, help="Limit frames for a short diagnostic recording"
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
source_dir = EXAMPLES / args.motion_source
robot_dir = (
    source_dir / "motion_lib/robot" if args.motion_source == PICO_KEY else source_dir
)
smpl_dir = source_dir / "motion_lib/smpl" if args.motion_source == PICO_KEY else None
if args.motion_source == "G1_motions" and args.motion_dir is None:
    parser.error("--motion-source G1_motions requires --motion-dir and --motion-key")
if args.motion_dir is not None:
    if args.motion_source != "G1_motions" or not args.motion_key:
        parser.error(
            "--motion-dir requires --motion-source G1_motions and --motion-key"
        )
    robot_dir = args.motion_dir.expanduser().resolve()
if not robot_dir.is_dir() or not list(robot_dir.glob("*.pkl")):
    raise FileNotFoundError(f"No example motions in {robot_dir}")
if args.motion_key and not (robot_dir / f"{args.motion_key}.pkl").is_file():
    raise FileNotFoundError(f"Motion key {args.motion_key!r} not found in {robot_dir}")
if smpl_dir is not None and not (smpl_dir / f"{PICO_KEY}.pkl").is_file():
    raise FileNotFoundError(f"Missing paired PICO SMPL motion in {smpl_dir}")
os.environ["PERCEPTIVE_SONIC_MOTION_LIBS"] = str(robot_dir)
os.environ["PERCEPTIVE_SONIC_MOTION_ENCODER"] = "smpl" if smpl_dir else "g1"
asset_root = os.environ.get("UNITREE_ISAAC_ASSET_ROOT")
if asset_root and Path(asset_root).is_dir():
    args.kit_args = " ".join(
        [
            args.kit_args or "",
            *(
                f"--/persistent/isaac/asset_root/{name}={asset_root}"
                for name in ("default", "cloud", "nvidia")
            ),
        ]
    ).strip()

app = AppLauncher(args).app

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import unitree_rl_lab.tasks  # noqa: F401
from gear_sonic.envs.manager_env.mdp import observations as sonic_obs
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import (
    PerceptiveSonicStudentDistillRunner,
    PerceptiveSonicTeacherOnPolicyRunner,
)
from unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_student_cfg import (
    PerceptiveSonicStudentRunnerCfg,
)
from unitree_rl_lab.tasks.perceptive_sonic.agents.rsl_rl_perceptive_sonic_teacher_cfg import (
    PerceptiveSonicTeacherPolicyCfg,
    PerceptiveSonicTeacherRunnerCfg,
)
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


@configclass
class PicoMotionRefCfg(ObsGroup):
    """Ten-frame SMPL reference consumed by the frozen SONIC encoder."""

    smpl_joints_multi_future_local_nonflat = ObsTerm(
        func=sonic_obs.smpl_joints_multi_future_local,
        params={"command_name": "motion", "non_flatten": True},
    )
    smpl_root_ori_b_multi_future = ObsTerm(
        func=sonic_obs.smpl_root_ori_b_mf,
        params={"command_name": "motion", "non_flatten": True},
    )
    joint_pos_multi_future_wrist_for_smpl = ObsTerm(
        func=sonic_obs.joint_pos_multi_future_select_joints_for_smpl,
        params={"command_name": "motion", "joints_idx": [23, 24, 25, 26, 27, 28]},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def terrain_column(generator, name: str) -> int:
    names = list(generator.sub_terrains)
    weights = np.array(
        [cfg.proportion for cfg in generator.sub_terrains.values()], dtype=np.float64
    )
    cdf = np.cumsum(weights / weights.sum())
    columns = [
        names[np.flatnonzero(col / generator.num_cols + 0.001 < cdf)[0]]
        for col in range(generator.num_cols)
    ]
    matches = [col for col, terrain_name in enumerate(columns) if terrain_name == name]
    if not matches:
        raise ValueError(
            f"Unknown terrain {name!r}; choose from {sorted(set(columns))}"
        )
    return matches[len(matches) // 2]


def pin_motion_and_terrain(env, motion_id: int, level: int, column: int) -> int:
    base = env.unwrapped
    cmd = base.command_manager.get_term("motion")
    ids = torch.full_like(cmd.motion_ids, motion_id)
    total = int(cmd.motion_lib.get_time_step_total(ids)[0].item())

    terrain = base.scene.terrain
    if not 0 <= level < terrain.terrain_origins.shape[0]:
        raise ValueError(f"terrain level {level} outside terrain rows")
    terrain.terrain_levels[:] = level
    terrain.terrain_types[:] = column
    terrain.env_origins[:] = terrain.terrain_origins[level, column]

    env_ids = torch.arange(base.num_envs, device=base.device, dtype=torch.long)
    cmd.motion_ids[:] = motion_id
    cmd.motion_start_time_steps.zero_()
    cmd.time_steps.zero_()
    cmd.motion_num_steps = cmd.motion_lib.get_motion_num_steps(cmd.motion_ids)
    cmd.future_motion_ids = cmd.motion_ids.repeat_interleave(cmd.num_future_frames)
    if hasattr(cmd, "smpl_future_motion_ids"):
        cmd.smpl_future_motion_ids = cmd.motion_ids.repeat_interleave(
            cmd.smpl_num_future_frames
        )

    cmd._rsi_xy_rebase_active = False
    joint_pos = cmd.joint_pos.clone()
    joint_vel = cmd.joint_vel.clone()
    if joint_pos.abs().amax() < 1e-5:
        joint_pos = cmd.robot.data.default_joint_pos.clone()
        joint_vel = torch.zeros_like(joint_pos)
    root = torch.cat(
        (
            cmd.body_pos_w[:, 0],
            cmd.body_quat_w[:, 0],
            cmd.body_lin_vel_w[:, 0],
            cmd.body_ang_vel_w[:, 0],
        ),
        dim=-1,
    )
    cmd.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    cmd.robot.write_root_state_to_sim(root, env_ids=env_ids)
    base.scene.write_data_to_sim()
    base.sim.forward()
    cmd._finalize_reset_geometry(env_ids)
    foot_ids = cmd.robot.find_bodies(
        ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
    )[0]
    foot_z = cmd.robot.data.body_pos_w[0, foot_ids, 2].amin().item()
    foot_xy = cmd.robot.data.body_pos_w[0, foot_ids, :2]
    mesh_z = cmd._spawn_height_query.sample_heights(foot_xy).amax().item()
    clearance = foot_z - mesh_z
    print(f"[record] spawn foot clearance={clearance:.3f} m", flush=True)
    if not np.isfinite(clearance) or clearance < 0.04:
        raise RuntimeError(
            f"Foot penetrates terrain at spawn: clearance={clearance:.3f} m"
        )
    base.observation_manager.reset(env_ids)
    base.observation_manager.compute(update_history=True)
    return total


def frame_from_env(env) -> np.ndarray:
    frame = env.unwrapped.render()
    if isinstance(frame, torch.Tensor):
        frame = frame.detach().cpu().numpy()
    if isinstance(frame, (list, tuple)):
        frame = frame[0]
    if frame is None:
        raise RuntimeError("Isaac Lab did not return an RGB frame")
    return np.asarray(frame, dtype=np.uint8)[..., :3]


def main() -> None:
    task = (
        "PerceptiveSonicTeacher-v0"
        if args.policy == "teacher"
        else "PerceptiveSonicStudent-v0"
    )
    default_checkpoint = (
        ROOT / "policy/teacher/privilege_teacher.pt"
        if args.policy == "teacher"
        else ROOT / "policy/student/depth_student.pt"
    )
    checkpoint = (args.checkpoint or default_checkpoint).expanduser().resolve()
    output_dir = (
        (args.output_dir or ROOT / "policy" / args.policy / "videos")
        .expanduser()
        .resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = parse_env_cfg(
        task,
        device=args.device,
        num_envs=1,
        entry_point_key="record_env_cfg_entry_point",
    )
    env_cfg.scene.num_envs = 1
    env_cfg.scene.terrain.num_envs = 1
    env_cfg.episode_length_s = 1e9
    env_cfg.commands.motion.motion_lib_cfg["motion_file"] = str(robot_dir)
    env_cfg.commands.motion.motion_lib_cfg["smpl_motion_file"] = (
        str(smpl_dir) if smpl_dir else None
    )
    env_cfg.commands.motion.motion_lib_cfg["adaptive_sampling"]["enable"] = False
    if args.motion_key:
        env_cfg.commands.motion.motion_lib_cfg["filter_motion_keys"] = [args.motion_key]
    env_cfg.commands.motion.max_num_load_motions = (
        1 if args.motion_key else len(list(robot_dir.glob("*.pkl")))
    )
    env_cfg.commands.motion.reference_contact_events_manifest = None
    env_cfg.commands.motion.sample_start_with_episode_horizon = False
    env_cfg.commands.motion.start_from_first_frame = True
    if smpl_dir:
        env_cfg.observations.motion_ref = PicoMotionRefCfg()
    env_cfg.curriculum.terrain_levels = None
    env_cfg.curriculum.r3a_gates = None
    env_cfg.terminations.persistent_path_no_progress = None
    for name in env_cfg.events.__dataclass_fields__:
        setattr(env_cfg.events, name, None)
    for name in env_cfg.rewards.__dataclass_fields__:
        setattr(env_cfg.rewards, name, None)
    for name in ("policy", "proprio_seq", "motion_ref"):
        group = getattr(env_cfg.observations, name, None)
        if group is not None:
            group.enable_corruption = False
    env_cfg.viewer.eye = (2.8, 3.8, 3.0)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.5)
    env_cfg.scene.height_scanner.debug_vis = args.policy == "teacher"

    agent_cfg = (
        PerceptiveSonicTeacherRunnerCfg()
        if args.policy == "teacher"
        else PerceptiveSonicStudentRunnerCfg()
    )
    agent_cfg.device = args.device
    smpl_names = [
        "smpl_joints_multi_future_local_nonflat",
        "smpl_root_ori_b_multi_future",
        "joint_pos_multi_future_wrist_for_smpl",
    ]
    if smpl_dir:
        agent_cfg.policy.motion_ref_names = smpl_names
        module_cfg = copy.deepcopy(agent_cfg.policy.sonic_module_cfg)
        module_cfg["encoder_sample_probs"] = {"g1": 0.0, "smpl": 1.0}
        agent_cfg.policy.sonic_module_cfg = module_cfg
    if smpl_dir and args.policy == "student":
        teacher_cfg = PerceptiveSonicTeacherPolicyCfg().to_dict()
        teacher_cfg["motion_ref_names"] = smpl_names
        teacher_cfg["sonic_module_cfg"] = copy.deepcopy(module_cfg)
        agent_cfg.teacher_policy = teacher_cfg

    env = gym.make(task, cfg=env_cfg, render_mode="rgb_array")
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_type = (
        PerceptiveSonicTeacherOnPolicyRunner
        if args.policy == "teacher"
        else PerceptiveSonicStudentDistillRunner
    )
    runner = runner_type(
        env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
    )
    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    cmd = env.unwrapped.command_manager.get_term("motion")
    cmd.set_is_evaluating(True)
    env.reset()
    source_fps = float(cmd.motion_lib.target_fps)
    keys = [str(key) for key in cmd.motion_lib.curr_motion_keys]
    if args.motion_key:
        if args.motion_key not in keys:
            raise ValueError(f"Unknown motion {args.motion_key!r}; choices: {keys}")
        selected = [args.motion_key]
    else:
        selected = sorted(keys)
    column = terrain_column(env_cfg.scene.terrain.terrain_generator, args.terrain_name)
    if args.policy == "teacher":
        env.unwrapped.scene["height_scanner"].set_debug_vis(True)
    camera_controller = getattr(env.unwrapped, "viewport_camera_controller", None)
    for key in selected:
        env.reset()
        motion_id = keys.index(key)
        remaining = pin_motion_and_terrain(env, motion_id, args.terrain_level, column)
        camera_controller.update_view_to_asset_root("robot")
        steps = min(remaining, args.max_steps or remaining)
        output = (
            output_dir
            / args.motion_source
            / f"{key}_L{args.terrain_level}_{args.terrain_name}.mp4"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[record] {args.policy}: {key}, {args.terrain_name} L{args.terrain_level}, steps={steps}",
            flush=True,
        )
        obs, extras = runner._get_observations(env)
        if args.policy == "teacher":
            obs, extras = runner._split_observation_groups(obs, extras)
        obs = runner._prepare_rollout_obs(obs, extras)
        for _ in range(3):
            frame_from_env(env)
        recorded = 0
        with (
            imageio.get_writer(
                output, fps=source_fps, codec="libx264", macro_block_size=16
            ) as video,
            torch.no_grad(),
        ):
            for _ in range(steps):
                actions = policy(obs)
                step_obs, _, dones, infos = env.step(actions)
                if args.policy == "teacher":
                    obs, extras = runner._split_observation_groups(step_obs, infos)
                else:
                    obs, extras = runner._get_observations(env)
                obs = runner._prepare_rollout_obs(obs, extras)
                camera_controller.update_view_to_asset_root("robot")
                video.append_data(frame_from_env(env))
                recorded += 1
                if recorded == 1 or recorded % 100 == 0:
                    print(f"[record] {key}: frames={recorded}", flush=True)
                if bool(dones.any()):
                    print(
                        f"[record] {key}: episode ended at step {recorded}", flush=True
                    )
                    break
        metadata = {
            "policy": args.policy,
            "motion_source": args.motion_source,
            "motion_key": key,
            "source_frames": remaining,
            "recorded_steps": recorded,
            "source_fps": source_fps,
            "terrain_name": args.terrain_name,
            "terrain_level": args.terrain_level,
            "terrain_column": column,
            "checkpoint": checkpoint.name,
        }
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"[record] wrote {output} ({recorded} frames)", flush=True)
    camera_handle = getattr(camera_controller, "_viewport_camera_update_handle", None)
    if camera_handle is not None:
        camera_handle.unsubscribe()
        camera_controller._viewport_camera_update_handle = None
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
