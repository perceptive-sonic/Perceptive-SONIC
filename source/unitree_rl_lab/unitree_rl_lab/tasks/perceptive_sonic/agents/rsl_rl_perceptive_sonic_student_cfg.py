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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/agents/rsl_rl_perceptive_sonic_student_cfg.py
# Description:
#     Released student policy and training configuration.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Released student policy and training configuration."""

from __future__ import annotations

from copy import deepcopy

from pathlib import Path
from typing import Any

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)
from .rsl_rl_perceptive_sonic_teacher_cfg import (
    SONIC_MODULE_CFG,
    SONIC_MOTION_REF_DIMS,
    sonic_checkpoint_path,
)

_TEACHER_DIR = Path(__file__).resolve().parents[6] / "policy/teacher"


@configclass
class PerceptiveSonicStudentPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: Any = "PerceptiveSonicStudentPolicy"
    init_noise_std: Any = 0.0
    noise_std_type: Any = "scalar"
    state_dependent_std: Any = False
    actor_obs_normalization: Any = {}
    critic_obs_normalization: Any = {}
    actor_hidden_dims: Any = [256, 256]
    critic_hidden_dims: Any = [256, 256, 256]
    activation: Any = "elu"
    freeze_sonic: Any = True
    residual_scale: Any = 1.0
    residual_mode: Any = "delta_a"
    architecture: Any = "intent"
    token_grid: Any = [4, 4]
    cnn_strides: Any = [2, 2]
    attn_heads: Any = 4
    perceptive_dim: Any = 64
    adaptor_hidden_dims: Any = [2048, 1024, 1024]
    query_fusion_mode: Any = "branch_mlp"
    query_hidden_dims: Any = None
    sequence_center_index: Any = -1
    proprio_term_dims: Any = [3, 29, 29, 29, 3]
    num_joint_actions: Any = 29
    intent_use_motion_ref: Any = True
    depth_shape: Any = [18, 32]
    depth_in_channels: Any = 10
    depth_use_full_sequence: Any = True
    depth_temporal_attention: Any = False
    perceptive_obs_groups: Any = {
        "actor_obs": "policy",
        "depth": "perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
    }
    motion_ref_names: Any = [
        "command_multi_future_nonflat",
        "motion_anchor_ori_b_mf_nonflat",
    ]
    motion_ref_dims: Any = deepcopy(SONIC_MOTION_REF_DIMS)
    sonic_module_cfg: Any = deepcopy(SONIC_MODULE_CFG)
    sonic_checkpoint: Any = sonic_checkpoint_path()
    teacher_checkpoint: Any = ""
    adaptor_embed_dim: Any = 256
    cross_attn_query: Any = "proprio_only"
    trunk_input: Any = "h_ctx_a_proprio"


@configclass
class PerceptiveSonicStudentBCCfg(RslRlPpoAlgorithmCfg):
    class_name: Any = "PerceptiveSonicStudentBC"
    num_learning_epochs: Any = 1
    num_mini_batches: Any = 4
    learning_rate: Any = 0.0005
    schedule: Any = "fixed"
    gamma: Any = 0.99
    lam: Any = 0.95
    entropy_coef: Any = 0.0
    desired_kl: Any = 0.01
    max_grad_norm: Any = 1.0
    value_loss_coef: Any = 0.0
    use_clipped_value_loss: Any = True
    clip_param: Any = 0.2
    normalize_advantage_per_mini_batch: Any = False
    rnd_cfg: Any = None
    symmetry_cfg: Any = None
    loss_type: Any = "huber"
    huber_delta: Any = 1.0
    token_loss_coef: Any = 0.5
    token_loss_type: Any = "huber"
    ctx_loss_coef: Any = 0.0
    ctx_loss_type: Any = "huber"
    query_loss_coef: Any = 0.0
    query_loss_type: Any = "huber"


@configclass
class PerceptiveSonicStudentRunnerCfg(RslRlOnPolicyRunnerCfg):
    seed: Any = 42
    device: Any = "cuda:0"
    num_steps_per_env: Any = 24
    max_iterations: Any = 30000
    empirical_normalization: Any = False
    obs_groups: Any = {}
    clip_actions: Any = None
    save_interval: Any = 500
    experiment_name: Any = "perceptive_sonic/student"
    run_name: Any = "student"
    logger: Any = "tensorboard"
    neptune_project: Any = "isaaclab"
    wandb_project: Any = "isaaclab"
    resume: Any = False
    load_run: Any = ".*"
    load_checkpoint: Any = "model_.*.pt"
    class_name: Any = "PerceptiveSonicStudentDistillRunner"
    motion_resample_interval: Any = 250
    collection_mode: Any = "student"
    teacher_run_dir: Any = str(_TEACHER_DIR)
    teacher_checkpoint: Any = str(_TEACHER_DIR / "privilege_teacher.pt")
    teacher_policy: Any = None
    rollout_filter: Any = {
        "enabled": True,
        "stall_max_s": 1.0,
        "stall_speed_eps": 0.05,
        "stall_ref_speed_min": 0.15,
        "max_lag_m": 1.5,
        "max_lat_m": 0.6,
        "drop_hard_terminate": False,
        "drop_stall_tail": False,
        "drop_lag_tail": False,
        "drop_lat_tail": False,
        "hard_lookback_s": 0.0,
        "moderate_lag_m": 0.75,
        "moderate_lat_m": 0.3,
    }
    enforce_teacher_rollout: Any = False
    ratio_teacher_rollout: Any = 0.0
    dagger_beta_start: Any = 0.0
    dagger_beta_end: Any = 0.0
    dagger_beta_decay_iters: Any = 1
    dagger_schedule_start_iter: Any = -1
    dagger_replay: Any = {"enabled": False}
    policy: PerceptiveSonicStudentPolicyCfg = PerceptiveSonicStudentPolicyCfg()
    algorithm: PerceptiveSonicStudentBCCfg = PerceptiveSonicStudentBCCfg()
