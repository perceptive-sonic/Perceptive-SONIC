# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Privileged Perceptive SONIC policy modules."""

from .actor_critic import PerceptiveSonicTeacherActorCritic
from .teacher_module import PerceptiveSonicTeacherModule

__all__ = ["PerceptiveSonicTeacherActorCritic", "PerceptiveSonicTeacherModule"]
