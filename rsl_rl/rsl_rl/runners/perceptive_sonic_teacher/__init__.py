# SPDX-License-Identifier: BSD-3-Clause
# See rsl_rl/LICENSE for the full license text.

"""Runners for Perceptive SONIC privileged Teacher training and evaluation."""

from .on_policy_runner import PerceptiveSonicTeacherOnPolicyRunner

__all__ = ["PerceptiveSonicTeacherOnPolicyRunner"]
