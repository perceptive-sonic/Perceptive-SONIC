# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""


import gymnasium as gym
import os
import pathlib
import sys

import unitree_rl_lab.tasks  # noqa: F401

tasks = []
for task_spec in gym.registry.values():
    if task_spec.id.startswith("PerceptiveSonic"):
        tasks.append(task_spec.id)

import argparse

import argcomplete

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
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument(
    "--video", action="store_true", default=False, help="Record videos during training."
)
parser.add_argument(
    "--video_length",
    type=int,
    default=500,
    help="Length of each recorded clip (in env steps / policy steps; default: 500).",
)
parser.add_argument(
    "--video_interval_iters",
    type=int,
    default=1000,
    help="Record one clip every N learning iterations (default: 1000). "
    "Converted to env steps via agent.num_steps_per_env.",
)
parser.add_argument(
    "--video_interval",
    type=int,
    default=None,
    help="Optional override: interval in env steps (Isaac Lab compatible). "
    "If set, takes precedence over --video_interval_iters.",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of environments to simulate."
)
parser.add_argument(
    "--task", type=str, default=None, choices=tasks, help="Name of the task."
)
parser.add_argument(
    "--seed", type=int, default=None, help="Seed used for the environment"
)
parser.add_argument(
    "--max_iterations", type=int, default=None, help="RL Policy training iterations."
)
parser.add_argument(
    "--distributed",
    action="store_true",
    default=False,
    help="Run training with multiple GPUs or nodes.",
)
parser.add_argument(
    "--distributed_motion_shard",
    action="store_true",
    default=False,
    help=(
        "Shard the MotionLib catalog by global RANK before normal local motion reloads. "
        "Use for full-catalog multi-node training when each rank should own a distinct motion pool."
    ),
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

_append_local_isaac_asset_root_kit_args(args_cli)

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(
    RSL_RL_VERSION
):
    if platform.system() == "Windows":
        cmd = [
            r".\isaaclab.bat",
            "-p",
            "-m",
            "pip",
            "install",
            f"rsl-rl-lib=={RSL_RL_VERSION}",
        ]
    else:
        cmd = [
            "./isaaclab.sh",
            "-p",
            "-m",
            "pip",
            "install",
            f"rsl-rl-lib=={RSL_RL_VERSION}",
        ]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import inspect
import shutil
import torch
from datetime import datetime

from rsl_rl.runners import (
    OnPolicyRunner,
    PerceptiveSonicStudentDistillRunner,
    PerceptiveSonicTeacherOnPolicyRunner,
)

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _disable_train_video_debug_vis(env_cfg) -> None:
    """Force-clean viewport for train-time RecordVideo (no sensor/command overlays)."""
    commands = getattr(env_cfg, "commands", None)
    if commands is not None:
        for name in dir(commands):
            if name.startswith("_"):
                continue
            term = getattr(commands, name, None)
            if term is None:
                continue
            if hasattr(term, "debug_vis"):
                term.debug_vis = False
            if hasattr(term, "debug_vis_body"):
                term.debug_vis_body = False

    scene = getattr(env_cfg, "scene", None)
    if scene is not None:
        for name in dir(scene):
            if name.startswith("_"):
                continue
            sens = getattr(scene, name, None)
            if sens is None:
                continue
            if hasattr(sens, "debug_vis"):
                sens.debug_vis = False

    observations = getattr(env_cfg, "observations", None)
    if observations is not None:
        for group_name in dir(observations):
            if group_name.startswith("_"):
                continue
            group = getattr(observations, group_name, None)
            if group is None:
                continue
            for term_name in dir(group):
                if term_name.startswith("_"):
                    continue
                term = getattr(group, term_name, None)
                if term is None:
                    continue
                params = getattr(term, "params", None)
                if isinstance(params, dict) and "debug_vis" in params:
                    params["debug_vis"] = False


def _prepare_train_video_viewer(env_cfg) -> None:
    """Follow env-0 robot with a clean third-person view (no debug overlays)."""
    viewer = getattr(env_cfg, "viewer", None)
    if viewer is None:
        return
    viewer.origin_type = "asset_root"
    viewer.env_index = 0
    viewer.asset_name = "robot"
    viewer.eye = (4.0, 4.0, 3.0)
    viewer.lookat = (0.0, 0.0, 0.8)


def _resolve_video_interval_steps(agent_cfg: RslRlOnPolicyRunnerCfg) -> tuple[int, str]:
    """Return (interval_steps, human-readable source)."""
    steps_per_iter = max(int(getattr(agent_cfg, "num_steps_per_env", 1)), 1)
    if args_cli.video_interval is not None:
        interval = max(int(args_cli.video_interval), 1)
        return interval, f"env-steps override={interval}"
    interval_iters = max(int(args_cli.video_interval_iters), 1)
    interval = interval_iters * steps_per_iter
    return (
        interval,
        f"every {interval_iters} iters × {steps_per_iter} steps/iter = {interval} env-steps",
    )


def _build_runner(env, agent_cfg: RslRlOnPolicyRunnerCfg, log_dir: str | None):
    """Instantiate the RSL-RL runner selected by ``agent_cfg.class_name``."""

    runner_cls = {
        "OnPolicyRunner": OnPolicyRunner,
        "PerceptiveSonicStudentDistillRunner": PerceptiveSonicStudentDistillRunner,
        "PerceptiveSonicTeacherOnPolicyRunner": PerceptiveSonicTeacherOnPolicyRunner,
    }.get(agent_cfg.class_name)
    if runner_cls is None:
        raise ValueError(
            f"Unsupported runner class_name={agent_cfg.class_name!r}. "
            "Expected one of: OnPolicyRunner, PerceptiveSonicTeacherOnPolicyRunner, "
            "PerceptiveSonicHierarchicalOnPolicyRunner, PerceptiveSonicStudentDistillRunner."
        )
    return runner_cls(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
    )


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlOnPolicyRunnerCfg,
):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = (
        args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    )
    agent_cfg.max_iterations = (
        args_cli.max_iterations
        if args_cli.max_iterations is not None
        else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = (
        args_cli.device if args_cli.device is not None else env_cfg.sim.device
    )

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # ``LOCAL_RANK`` repeats on each node.  Use global RANK so independent
        # Isaac environments, terrain randomization, and native MotionLib draws
        # are not duplicated by two one-GPU nodes.
        global_rank = int(os.environ.get("RANK", str(app_launcher.local_rank)))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        seed = agent_cfg.seed + global_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

        if args_cli.distributed_motion_shard:
            from unitree_rl_lab.tasks.perceptive_sonic.mdp.utils.distributed_training import (
                configure_rank_sharded_motion_library,
            )

            motion_cfg = getattr(getattr(env_cfg, "commands", None), "motion", None)
            if motion_cfg is None:
                raise ValueError(
                    "--distributed_motion_shard requires env.commands.motion."
                )
            shard = configure_rank_sharded_motion_library(
                motion_cfg, rank=global_rank, world_size=world_size
            )
            print(
                "[INFO] Distributed MotionLib shard enabled: "
                f"rank={shard['rank']}/{shard['world_size']}; "
                "normal max_num_load_motions remains per rank."
            )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # Train-time video: clean viewport, no debug overlays (Isaac Lab RecordVideo path).
    if args_cli.video:
        _disable_train_video_debug_vis(env_cfg)
        _prepare_train_video_viewer(env_cfg)

    # create isaac environment
    env = gym.make(
        args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None
    )

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        # Most resumes use the current experiment root.  A policy warm-start
        # (e.g. Student BC -> Student PPO) may intentionally load from a
        # different experiment while retaining a distinct output directory.
        resume_log_root = getattr(agent_cfg, "resume_log_root", "")
        if resume_log_root:
            resume_log_root = os.path.abspath(os.path.expanduser(resume_log_root))
        else:
            resume_log_root = log_root_path
        resume_path = get_checkpoint_path(
            resume_log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
        )

    # wrap for video recording
    if args_cli.video:
        video_interval_steps, video_interval_desc = _resolve_video_interval_steps(
            agent_cfg
        )
        video_folder = os.path.join(log_dir, "videos", "train")
        video_kwargs = {
            "video_folder": video_folder,
            "step_trigger": lambda step, interval=video_interval_steps: (
                step % interval == 0
            ),
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print(f"[INFO] Video interval: {video_interval_desc}")
        print(f"[INFO] Video folder: {video_folder}")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    runner = _build_runner(env, agent_cfg, log_dir=log_dir)
    # torchrun starts all ranks independently, so crossing a wall-clock second
    # must not create separate log directories.  The runner has initialized the
    # NCCL group at this point; rank 0 owns the canonical directory.
    if args_cli.distributed:
        shared_log_dir = [log_dir if runner.gpu_global_rank == 0 else None]
        torch.distributed.broadcast_object_list(shared_log_dir, src=0)
        log_dir = str(shared_log_dir[0])
        runner.log_dir = log_dir
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        load_optimizer = bool(getattr(agent_cfg, "resume_load_optimizer", True))
        print(f"[INFO]: resume_load_optimizer={load_optimizer}")
        runner.load(resume_path, load_optimizer=load_optimizer)

    # Rank 0 owns the shared run directory.  Avoid concurrent yaml/cfg writes
    # from every node; nonzero ranks have logging disabled by the runner.
    if not runner.disable_logs:
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        export_deploy_cfg(env.unwrapped, log_dir)
        # copy the environment configuration file to the log directory
        shutil.copy(
            inspect.getfile(env_cfg.__class__),
            os.path.join(
                log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))
            ),
        )

    # run training
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True
    )

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
