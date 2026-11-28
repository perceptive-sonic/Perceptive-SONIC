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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/__init__.py
# Description:
#     Public Perceptive SONIC tasks.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Public Perceptive SONIC tasks."""

import gymnasium as gym

_ENTRY_POINT = "unitree_rl_lab.tasks.perceptive_sonic.envs:PerceptiveSonicRLEnv"


gym.register(
    id="PerceptiveSonicTeacher-v0",
    entry_point=_ENTRY_POINT,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.perceptive_sonic_env_cfg:PerceptiveSonicTeacherEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.perceptive_sonic_env_cfg:PerceptiveSonicTeacherEnvCfg",
        "record_env_cfg_entry_point": f"{__name__}.perceptive_sonic_env_cfg:PerceptiveSonicTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_perceptive_sonic_teacher_cfg:PerceptiveSonicTeacherRunnerCfg",
    },
)

gym.register(
    id="PerceptiveSonicStudent-v0",
    entry_point=_ENTRY_POINT,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.perceptive_sonic_env_cfg:PerceptiveSonicStudentEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.perceptive_sonic_env_cfg:PerceptiveSonicStudentEnvCfg",
        "record_env_cfg_entry_point": f"{__name__}.perceptive_sonic_env_cfg:PerceptiveSonicStudentEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_perceptive_sonic_student_cfg:PerceptiveSonicStudentRunnerCfg",
    },
)
