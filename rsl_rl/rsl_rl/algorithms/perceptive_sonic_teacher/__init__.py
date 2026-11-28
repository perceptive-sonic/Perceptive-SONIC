# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Perceptive SONIC privileged Teacher algorithms."""

from .grouped_gae_ppo import PerceptiveSonicTeacherGroupedGAEPPO
from .ppo import PerceptiveSonicTeacherPPO

__all__ = [
    "PerceptiveSonicTeacherPPO",
    "PerceptiveSonicTeacherGroupedGAEPPO",
]
