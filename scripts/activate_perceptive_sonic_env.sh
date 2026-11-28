#!/usr/bin/env bash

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
# File: - scripts/activate_perceptive_sonic_env.sh
# Description:
#     Source after activating a Python environment with Isaac Lab and
#     Isaac Sim.
#
# Version: 0.1.0
# Date: 2026-11-12

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${GEAR_SONIC_ROOT:?Set GEAR_SONIC_ROOT to the cloned GEAR-SONIC repository}"
if [[ ! -d "${GEAR_SONIC_ROOT}/gear_sonic" ]]; then
    echo "GEAR_SONIC_ROOT must point to the GR00T-WholeBodyControl repository root" >&2
    return 1
fi
export PYTHONPATH="${REPO_ROOT}/source/unitree_rl_lab:${REPO_ROOT}/rsl_rl:${GEAR_SONIC_ROOT}:${PYTHONPATH:-}"
export PERCEPTIVE_SONIC_CHECKPOINT="${PERCEPTIVE_SONIC_CHECKPOINT:-${GEAR_SONIC_ROOT}/sonic_release/last.pt}"
if [[ ! -f "${PERCEPTIVE_SONIC_CHECKPOINT}" ]]; then
    echo "SONIC checkpoint missing: ${PERCEPTIVE_SONIC_CHECKPOINT}" >&2
    echo "Run ${GEAR_SONIC_ROOT}/download_from_hf.py --training --no-smpl" >&2
    return 1
fi
: "${PERCEPTIVE_SONIC_MOTION_LIBS:?Set PERCEPTIVE_SONIC_MOTION_LIBS to the database train or test directory}"
