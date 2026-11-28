# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a released policy checkpoint interactively."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import pathlib

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


def _append_local_isaac_asset_root_kit_args(args_cli):
    configured_root = os.environ.get("UNITREE_ISAAC_ASSET_ROOT")
    if not configured_root:
        return
    local_asset_root = pathlib.Path(configured_root)
    if not local_asset_root.exists():
        return

    root = str(local_asset_root)
    local_asset_root_args = [
        f"--/persistent/isaac/asset_root/default={root}",
        f"--/persistent/isaac/asset_root/cloud={root}",
        f"--/persistent/isaac/asset_root/nvidia={root}",
    ]
    args_cli.kit_args = " ".join(
        [args_cli.kit_args or "", *local_asset_root_args]
    ).strip()


# add argparse arguments
parser = argparse.ArgumentParser(description="Play a released policy checkpoint.")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of environments to simulate."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--real-time",
    action="store_true",
    default=False,
    help="Run in real-time, if possible.",
)
parser.add_argument("--max-steps", type=int, help="Stop after this many control steps.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.task == "PerceptiveSonicStudent-v0":
    args_cli.enable_cameras = True

_append_local_isaac_asset_root_kit_args(args_cli)

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import torch
import unitree_rl_lab.tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_tasks.utils import get_checkpoint_path
from rsl_rl.runners import (
    OnPolicyRunner,
    PerceptiveSonicStudentDistillRunner,
    PerceptiveSonicTeacherOnPolicyRunner,
)
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def _build_runner(env, agent_cfg: RslRlOnPolicyRunnerCfg, log_dir: str | None):
    runner_cls = {
        "OnPolicyRunner": OnPolicyRunner,
        "PerceptiveSonicTeacherOnPolicyRunner": PerceptiveSonicTeacherOnPolicyRunner,
        "PerceptiveSonicStudentDistillRunner": PerceptiveSonicStudentDistillRunner,
    }.get(agent_cfg.class_name)
    if runner_cls is None:
        raise ValueError(
            f"Unsupported runner class_name={agent_cfg.class_name!r}. "
            "Expected one of: OnPolicyRunner, PerceptiveSonicTeacherOnPolicyRunner, "
            "PerceptiveSonicStudentDistillRunner."
        )
    return runner_cls(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
    )


def _configure_play_env(env_cfg, *, num_envs: int | None, is_student: bool) -> None:
    env_cfg.scene.num_envs = num_envs or 1
    env_cfg.scene.terrain.num_envs = env_cfg.scene.num_envs
    env_cfg.episode_length_s = 1e9
    env_cfg.curriculum.terrain_levels = None
    env_cfg.curriculum.r3a_gates = None
    for name in env_cfg.events.__dataclass_fields__:
        setattr(env_cfg.events, name, None)
    for name in env_cfg.rewards.__dataclass_fields__:
        setattr(env_cfg.rewards, name, None)
    env_cfg.commands.motion.reference_contact_events_manifest = None
    env_cfg.commands.motion.sample_start_with_episode_horizon = False
    env_cfg.commands.motion.start_from_first_frame = True
    env_cfg.commands.motion.max_num_load_motions = 128
    env_cfg.terminations.persistent_path_no_progress = None
    for group in ("policy", "proprio_seq", "motion_ref"):
        term = getattr(env_cfg.observations, group, None)
        if term is not None:
            term.enable_corruption = False
    env_cfg.scene.height_scanner.debug_vis = not is_student


def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    _configure_play_env(
        env_cfg,
        num_envs=args_cli.num_envs,
        is_student=args_cli.task == "PerceptiveSonicStudent-v0",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(
        args_cli.task, args_cli
    )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print(
                "[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task."
            )
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint
        )

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    runner = _build_runner(env, agent_cfg, log_dir=None)
    runner.load(resume_path, load_optimizer=False)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    env.unwrapped.command_manager.get_term("motion").set_is_evaluating(True)
    env.reset()

    dt = env.unwrapped.step_dt

    # reset environment
    # Current Isaac Lab wrapper returns a TensorDict; convert to the policy tensor
    # expected by this project's rsl-rl inference policy.
    is_student = isinstance(runner, PerceptiveSonicStudentDistillRunner)
    obs, extras = runner._get_observations(env)
    if not is_student:
        obs, extras = runner._split_observation_groups(obs, extras)
    obs = runner._prepare_rollout_obs(obs, extras)
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping (Teacher: joints via Δh decode; others: policy actions)
            actions = policy(obs)
            # env stepping
            step_obs, _, _, step_extras = env.step(actions)
            if is_student:
                obs, extras = runner._get_observations(env)
            else:
                obs, extras = runner._split_observation_groups(step_obs, step_extras)
            obs = runner._prepare_rollout_obs(obs, extras)
        timestep += 1
        if args_cli.max_steps is not None and timestep >= args_cli.max_steps:
            break
        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    camera_controller = getattr(env.unwrapped, "viewport_camera_controller", None)
    camera_handle = getattr(camera_controller, "_viewport_camera_update_handle", None)
    if camera_handle is not None:
        camera_handle.unsubscribe()
        camera_controller._viewport_camera_update_handle = None
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
