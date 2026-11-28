#!/usr/bin/env python3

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
# File: - scripts/perceptive_sonic/verify_student_onnx.py
# Description:
#     Compare the exported ONNX with its source Depth Student checkpoint.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Compare the exported ONNX with its source Depth Student checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from export_student_onnx import (
    ENCODER_OBS_DIM,
    PerceptiveExportWrapper,
    _REPO_ROOT,
    _load_policy,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Student ONNX matches PyTorch export wrapper"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    parser.add_argument("--sonic-release", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
    policy = _load_policy(
        args.checkpoint.expanduser().resolve(),
        args.repo_root.expanduser().resolve(),
        device,
        args.sonic_release,
    )
    wrapper = PerceptiveExportWrapper(policy).to(device).eval()
    rng = np.random.default_rng(0)
    encoder_obs = rng.standard_normal((1, ENCODER_OBS_DIM), dtype=np.float32)
    encoder_obs[0, :4] = 0.0
    encoder_obs[0, 0] = 1.0  # g1 mode
    values = {
        "proprio": rng.standard_normal((1, 930), dtype=np.float32),
        "encoder_obs": encoder_obs,
        "depth": rng.random((1, int(policy.student_module.depth_encoder.cnn[0].in_channels), 18, 32), dtype=np.float32),
    }
    providers = ["CPUExecutionProvider"]
    if not args.cpu:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(str(args.onnx.expanduser()), providers=providers)
    for index, mode in enumerate(("g1", "teleop", "smpl")):
        values["encoder_obs"][0, :4] = 0.0
        values["encoder_obs"][0, index] = 1.0
        with torch.inference_mode():
            torch_result = wrapper(
                *(torch.from_numpy(values[n]).to(device) for n in ("proprio", "encoder_obs", "depth"))
            ).cpu().numpy()
        onnx_result = session.run(["action"], values)[0]
        if onnx_result.shape != (1, 29):
            raise SystemExit(f"Unexpected action shape: {onnx_result.shape}")
        error = float(np.max(np.abs(torch_result - onnx_result)))
        print(f"mode={mode} max_abs_error={error:.8g}")
        if not np.allclose(torch_result, onnx_result, atol=args.atol, rtol=0.0):
            raise SystemExit(f"ONNX mismatch ({mode}): {error} > atol={args.atol}")


if __name__ == "__main__":
    main()
