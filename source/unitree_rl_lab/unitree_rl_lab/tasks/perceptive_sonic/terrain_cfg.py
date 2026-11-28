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
# File: - source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/terrain_cfg.py
# Description:
#     Terrain curriculum shared by the privileged and depth policies.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Terrain curriculum shared by the privileged and depth policies."""

from isaaclab.terrains import (
    HfDiscreteObstaclesTerrainCfg,
    HfInvertedPyramidStairsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfPyramidStairsTerrainCfg,
    HfRandomUniformTerrainCfg,
    MeshPlaneTerrainCfg,
    TerrainGeneratorCfg,
)


TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=(10.0, 10.0),
    border_width=20.0,
    border_height=1.0,
    num_rows=12,
    num_cols=33,
    color_scheme="none",
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.10),
        "pyramid_stairs": HfPyramidStairsTerrainCfg(
            proportion=0.19,
            step_height_range=(0.05, 0.20),
            step_width=0.40,
            platform_width=3.0,
            border_width=1.0,
        ),
        "inverse_pyramid_stairs": HfInvertedPyramidStairsTerrainCfg(
            proportion=0.19,
            step_height_range=(0.05, 0.20),
            step_width=0.40,
            platform_width=3.0,
            border_width=1.0,
        ),
        "rough_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.13,
            slope_range=(0.0, 0.5),
            platform_width=3.0,
            border_width=1.0,
        ),
        "discrete_obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.13,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.4, 0.6),
            obstacle_height_range=(0.04, 0.10),
            num_obstacles=120,
            platform_width=3.0,
            border_width=1.0,
        ),
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.13,
            noise_range=(0.05, 0.12),
            noise_step=0.01,
            border_width=1.0,
        ),
        "random_grid": HfDiscreteObstaclesTerrainCfg(
            proportion=0.13,
            obstacle_height_mode="fixed",
            obstacle_width_range=(0.4, 1.2),
            obstacle_height_range=(0.02, 0.20),
            num_obstacles=150,
            platform_width=1.5,
            border_width=0.5,
        ),
    },
)
