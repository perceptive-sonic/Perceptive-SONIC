# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Neural-network components for reinforcement learning."""

from .actor_critic import ActorCritic
from .actor_critic_recurrent import ActorCriticRecurrent
from .normalizer import EmpiricalNormalization
from .perceptive_sonic_student import (
    PerceptiveSonicStudentModule,
    PerceptiveSonicStudentPolicy,
    assemble_student_obs_dict,
    resolve_student_obs_cfg,
)
from .perceptive_sonic_teacher import PerceptiveSonicTeacherActorCritic
from .rnd import RandomNetworkDistillation
from .sonic import (
    SonicActorCritic,
    SonicBaseModule,
    SonicDecoderModule,
    SonicEncoderModule,
    SonicUniversalTokenizer,
    UniversalTokenModule,
    build_sonic_env_config,
)
from .student_teacher import StudentTeacher
from .student_teacher_recurrent import StudentTeacherRecurrent

__all__ = [
    "ActorCritic",
    "ActorCriticRecurrent",
    "EmpiricalNormalization",
    "PerceptiveSonicStudentModule",
    "PerceptiveSonicStudentPolicy",
    "PerceptiveSonicTeacherActorCritic",
    "RandomNetworkDistillation",
    "SonicActorCritic",
    "SonicBaseModule",
    "SonicDecoderModule",
    "SonicEncoderModule",
    "SonicUniversalTokenizer",
    "StudentTeacher",
    "StudentTeacherRecurrent",
    "UniversalTokenModule",
    "assemble_student_obs_dict",
    "build_sonic_env_config",
    "resolve_student_obs_cfg",
]
