# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Implementation of different RL agents."""

from .distillation import Distillation
from .perceptive_sonic_student import PerceptiveSonicStudentBC
from .perceptive_sonic_teacher import (
    PerceptiveSonicTeacherGroupedGAEPPO,
    PerceptiveSonicTeacherPPO,
)
from .ppo import PPO

__all__ = [
    "PPO",
    "Distillation",
    "PerceptiveSonicStudentBC",
    "PerceptiveSonicTeacherPPO",
    "PerceptiveSonicTeacherGroupedGAEPPO",
]
