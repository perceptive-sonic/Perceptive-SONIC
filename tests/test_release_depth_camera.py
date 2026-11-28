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
# File: - tests/test_release_depth_camera.py
# Description:
#     Golden depth preprocessing output from the published Student camera
#     pipeline.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Golden depth preprocessing output from the published Student camera pipeline."""

import importlib.util
import random
import sys
from pathlib import Path

import torch


def test_depth_pipeline_matches_reference_output():
    path = (
        Path(__file__).resolve().parents[1]
        / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/sensor/depth_noise.py"
    )
    spec = importlib.util.spec_from_file_location("release_depth_noise", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    image = (
        torch.arange(8 * 36 * 64, dtype=torch.float32).reshape(8, 36, 64, 1) % 301
    ) / 100
    image[:, :6, :10] = 0.05
    torch.manual_seed(173)
    random.seed(173)
    transforms = [
        module.DepthSteroNoiseCfg(),
        module.DepthArtifactNoiseCfg(),
        module.DepthArtifactNoiseCfg(noise_value=30.0),
        module.GaussianBlurNoiseCfg(kernel_size=3, sigma=1.0),
        module.CropAndResizeCfg(crop_region=(18, 0, 16, 16)),
        module.DepthNormalizationCfg(depth_range=(0.0, 2.5)),
    ]
    for cfg in transforms:
        image = module.apply_depth_transform(image, cfg, torch.arange(8))

    assert image.shape == (8, 18, 32, 1)
    torch.testing.assert_close(image.sum(), torch.tensor(2827.7537), atol=0.01, rtol=0)
    torch.testing.assert_close(
        image.flatten()[[0, 1, 19, 400, 1123, 4000]],
        torch.tensor(
            [0.7427862, 0.7464048, 0.8204503, 0.5951266, 0.7188540, 0.3709024]
        ),
        atol=1e-5,
        rtol=0,
    )
