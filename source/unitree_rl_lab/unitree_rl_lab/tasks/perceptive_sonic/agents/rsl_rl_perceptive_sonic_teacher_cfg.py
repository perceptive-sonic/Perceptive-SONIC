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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/agents/rsl_rl_perceptive_sonic_teacher_cfg.py
# Description:
#     Released teacher policy and training configuration.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Released teacher policy and training configuration."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import G1_29DOF_JOINT_ORDER

SONIC_MODULE_CFG = {
    "num_future_frames": 10,
    "proprioception_features": ["actor_obs"],
    "encoder_sample_probs": {"g1": 1.0, "smpl": 0.0},
    "num_fsq_levels": 32,
    "fsq_level_list": 32,
    "max_num_tokens": 2,
    "quantizer": {"_target_": "vector_quantize_pytorch.FSQ"},
    "encoders": {
        "g1": {
            "inputs": [
                "command_multi_future_nonflat",
                "motion_anchor_ori_b_mf_nonflat",
            ],
            "params": {
                "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
                "input_dim": None,
                "output_dim": None,
                "num_input_temporal_dims": 10,
                "num_output_temporal_dims": 2,
                "module_config_dict": {
                    "layer_config": {
                        "type": "MLP",
                        "hidden_dims": [2048, 1024, 512, 512],
                        "activation": "SiLU",
                    }
                },
            },
        },
        "smpl": {
            "inputs": [
                "smpl_joints_multi_future_local_nonflat",
                "smpl_root_ori_b_multi_future",
                "joint_pos_multi_future_wrist_for_smpl",
            ],
            "params": {
                "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
                "input_dim": None,
                "output_dim": None,
                "num_input_temporal_dims": 10,
                "num_output_temporal_dims": 2,
                "module_config_dict": {
                    "layer_config": {
                        "type": "MLP",
                        "hidden_dims": [2048, 1024, 512, 512],
                        "activation": "SiLU",
                    }
                },
            },
        },
    },
    "decoders": {
        "g1_dyn": {
            "inputs": ["token_flattened", "proprioception"],
            "outputs": ["action"],
            "has_temporal_dim": False,
            "params": {
                "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
                "input_dim": None,
                "output_dim": None,
                "num_input_temporal_dims": None,
                "num_output_temporal_dims": None,
                "module_config_dict": {
                    "layer_config": {
                        "type": "MLP",
                        "hidden_dims": [2048, 2048, 1024, 1024, 512, 512],
                        "activation": "SiLU",
                    }
                },
            },
        },
        "g1_kin": {
            "inputs": ["token"],
            "outputs": [
                "command_multi_future_nonflat",
                "motion_anchor_ori_b_mf_nonflat",
            ],
            "has_temporal_dim": True,
            "params": {
                "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
                "input_dim": None,
                "output_dim": None,
                "num_input_temporal_dims": 2,
                "num_output_temporal_dims": 10,
                "module_config_dict": {
                    "layer_config": {
                        "type": "MLP",
                        "hidden_dims": [2048, 1024, 512, 512],
                        "activation": "SiLU",
                    }
                },
            },
        },
    },
}

SONIC_MOTION_REF_DIMS = {
    "command_multi_future_nonflat": (10, 58),
    "motion_anchor_ori_b_mf_nonflat": (10, 6),
    "smpl_joints_multi_future_local_nonflat": (10, 72),
    "smpl_root_ori_b_multi_future": (10, 6),
    "joint_pos_multi_future_wrist_for_smpl": (10, 6),
    "encoder_index": (10, 2),
}


def sonic_checkpoint_path() -> str:
    override = os.environ.get("PERCEPTIVE_SONIC_CHECKPOINT")
    if override:
        return str(Path(override).expanduser())
    root_value = os.environ.get("GEAR_SONIC_ROOT")
    if not root_value:
        raise RuntimeError("Set GEAR_SONIC_ROOT to the GR00T-WholeBodyControl checkout")
    root = Path(root_value).expanduser()
    return str(root / "sonic_release/last.pt")


@configclass
class PerceptiveSonicTeacherPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: Any = "PerceptiveSonicTeacherActorCritic"
    init_noise_std: Any = [0.05] * 29
    noise_std_type: Any = "scalar"
    state_dependent_std: Any = False
    actor_obs_normalization: Any = {}
    critic_obs_normalization: Any = {}
    actor_hidden_dims: Any = [256, 256]
    critic_hidden_dims: Any = [256, 256, 256]
    activation: Any = "elu"
    train_action_std: Any = True
    residual_mode: Any = "delta_a"
    residual_scale: Any = 1.0
    delta_a_joint_group: Any = "all"
    delta_a_active_joint_names: Any = list(G1_29DOF_JOINT_ORDER)
    min_noise_std: Any = [0.001] * 29
    max_noise_std: Any = [0.5] * 29
    architecture: Any = "intent"
    token_grid: Any = [4, 4]
    attn_heads: Any = 4
    intent_use_terrain_tokens: Any = True
    resume_std_reset: Any = False
    resume_std_reset_threshold: Any = 0.14
    resume_noise_std: Any = 0.08
    freeze_sonic: Any = True
    perceptive_dim: Any = 64
    encoder_hidden_dims: Any = [256, 256]
    adaptor_hidden_dims: Any = [2048, 1024, 1024]
    adaptor_embed_dim: Any = 256
    enable_foot_patch_recon: Any = False
    foot_patch_recon_hidden_dim: Any = 128
    foot_patch_dim: Any = 72
    intent_hidden_dims: Any = None
    control_hidden_dims: Any = None
    query_fusion_mode: Any = "branch_mlp"
    query_hidden_dims: Any = None
    cross_attn_query: Any = "foot_xy_dual"
    trunk_input: Any = "h_ctx_a_proprio"
    a_sonic_history_length: Any = 1
    enable_foothold_critic: Any = True
    enable_safety_critic: Any = True
    sequence_center_index: Any = -1
    proprio_term_dims: Any = [3, 29, 29, 29, 3]
    num_joint_actions: Any = 29
    perceptive_obs_groups: Any = {
        "actor_obs": "policy",
        "height_map": "teacher_perception",
        "proprio_seq": "proprio_seq",
        "motion_ref": "motion_ref",
        "foot_xy_scanner": "foot_xy_scanner",
    }
    motion_ref_names: Any = [
        "command_multi_future_nonflat",
        "motion_anchor_ori_b_mf_nonflat",
    ]
    motion_ref_dims: Any = deepcopy(SONIC_MOTION_REF_DIMS)
    sonic_module_cfg: Any = deepcopy(SONIC_MODULE_CFG)
    sonic_checkpoint: Any = sonic_checkpoint_path()


@configclass
class PerceptiveSonicTeacherPPOCfg(RslRlPpoAlgorithmCfg):
    class_name: Any = "PerceptiveSonicTeacherGroupedGAEPPO"
    num_learning_epochs: Any = 5
    num_mini_batches: Any = 4
    learning_rate: Any = 0.0001
    schedule: Any = "adaptive"
    gamma: Any = 0.99
    lam: Any = 0.95
    entropy_coef: Any = 0.0015
    desired_kl: Any = 0.01
    max_grad_norm: Any = 1.0
    value_loss_coef: Any = 1.0
    use_clipped_value_loss: Any = True
    clip_param: Any = 0.2
    normalize_advantage_per_mini_batch: Any = False
    rnd_cfg: Any = None
    symmetry_cfg: Any = None
    critic_learning_rate: Any = 0.001
    adaptive_lr_min: Any = 1e-05
    adaptive_lr_max: Any = 0.0002
    residual_magnitude_coef: Any = 0.0
    residual_velocity_coef: Any = 0.0
    residual_acceleration_coef: Any = 0.0
    foot_patch_recon_coef: Any = 0.0
    flat_identity_coef: Any = 0.03
    upper_waist_residual_magnitude_coef: Any = 0.01
    gradient_diag_interval: Any = 50
    flat_local_flat_dh: Any = 0.05
    flat_local_hard_dh: Any = 0.2
    flat_local_crop_x_back: Any = 0.15
    flat_local_crop_x_front: Any = 0.45
    flat_local_crop_y_half_width: Any = 0.25
    flat_height_var_threshold: Any = 0.0001
    flat_identity_gate_mode: Any = "variance"
    foothold_reward_terms: Any = [
        "track_sonic_anchor_pos_xy",
        "track_sonic_anchor_rel_z",
        "track_sonic_anchor_lin_vel_xy",
        "track_sonic_anchor_ori",
        "track_sonic_upper_pos",
        "track_sonic_upper_ori",
        "track_sonic_upper_lin_vel",
        "track_sonic_upper_ang_vel",
        "track_sonic_lower_pos",
        "track_sonic_lower_ori",
        "track_sonic_lower_lin_vel",
        "track_sonic_lower_ang_vel",
        "action_rate_l2",
        "residual_rate_low_ref_vel_xy",
        "anti_shake_ang_vel",
        "feet_acc",
    ]
    safety_reward_terms: Any = [
        "illegal_out_of_window",
        "contact_duration_shortfall",
        "extra_contact_rising_edge",
        "foot_slip",
        "foot_stumble",
        "unsupported_touchdown",
        "undesired_contacts",
        "joint_limit",
        "is_terminated",
        "foot_swept_clearance_gaussian",
    ]
    group_names: Any = ["task", "style", "physics"]
    balance_group_advantages: Any = False


@configclass
class PerceptiveSonicTeacherRunnerCfg(RslRlOnPolicyRunnerCfg):
    seed: Any = 42
    device: Any = "cuda:0"
    num_steps_per_env: Any = 24
    max_iterations: Any = 28500
    empirical_normalization: Any = False
    obs_groups: Any = {}
    clip_actions: Any = None
    save_interval: Any = 500
    experiment_name: Any = "perceptive_sonic/teacher"
    run_name: Any = "teacher"
    logger: Any = "tensorboard"
    neptune_project: Any = "isaaclab"
    wandb_project: Any = "isaaclab"
    resume: Any = False
    load_run: Any = ""
    load_checkpoint: Any = "model_.*.pt"
    class_name: Any = "PerceptiveSonicTeacherOnPolicyRunner"
    motion_resample_interval: Any = 250
    resume_load_optimizer: Any = True
    policy: PerceptiveSonicTeacherPolicyCfg = PerceptiveSonicTeacherPolicyCfg()
    algorithm: PerceptiveSonicTeacherPPOCfg = PerceptiveSonicTeacherPPOCfg()
