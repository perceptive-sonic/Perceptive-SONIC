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
# File: - tests/test_release_retarget.py
# Description:
#     Frozen AMASS-to-G1 retargeting inputs and settings.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Frozen AMASS-to-G1 retargeting inputs and settings."""

import hashlib
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RETARGET = ROOT / "source/unitree_rl_lab/unitree_rl_lab/retarget"


def test_retarget_assets_match_reference_release():
    expected = {
        "assets/unitree_g1/g1_mocap_29dof.xml": "351b4c41df5558704c4c82363df8ac1d9967005bbfaa7fd299548e94ac6bc344",
        "config/correspondence/gmr/amass_to_unitree_g1.yaml": "3902395bc2fb8003c72512b473348fe44ea1c6916c96a90e613f92ceb4c0c6c7",
        "config/correspondence/optim_shape/amass_to_unitree_g1.yaml": "a5aab6e1be85d268f771a7905ea8de693df89aea041a64a5dad752144e735ffb",
    }
    for relative, digest in expected.items():
        with (RETARGET / relative).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == digest


def test_retarget_defaults_and_robot_geometry(tmp_path):
    pytest.importorskip("mink")
    mujoco = pytest.importorskip("mujoco")
    from scripts.perceptive_sonic.retarget_amass import make_configs, prepare_robot_xml

    sonic_root = os.environ.get("GEAR_SONIC_ROOT")
    if not sonic_root:
        pytest.skip("GEAR_SONIC_ROOT is required for the G1 mesh check")
    generated = prepare_robot_xml(Path(sonic_root), tmp_path / "g1.xml")
    config, solver, formatter = make_configs(tmp_path, tmp_path, generated, 6000, True)
    assert (config.target_fps, config.use_optimized_shape, config.optim_iterations) == (
        30,
        True,
        6000,
    )
    assert (solver.solver, solver.damping, solver.use_velocity_limit) == (
        "daqp",
        0.5,
        False,
    )
    assert (formatter.height_adjust, formatter.root_offset, formatter.quat_order) == (
        True,
        False,
        "xyzw",
    )
    model = mujoco.MjModel.from_xml_path(str(generated))
    assert (model.nq, model.nv, model.nu, model.nmesh) == (36, 35, 29, 35)
