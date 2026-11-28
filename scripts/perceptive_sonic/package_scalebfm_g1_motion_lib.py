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
# File: - scripts/perceptive_sonic/package_scalebfm_g1_motion_lib.py
# Description:
#     Package retargeted G1 motions as flat SONIC MotionLib PKLs.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Package retargeted G1 motions as flat SONIC MotionLib PKLs.

The input contains one nested ``.pkl`` per AMASS clip with ``root_pos``,
``root_rot`` (xyzw), ``dof_pos`` and ``fps``.  SONIC expects each catalog file
to be an outer ``{motion_key: payload}`` mapping and performs FK from a 30-body
axis-angle array.  This tool is deliberately G1-only: it does not load SMPL,
resample trajectories, or apply quality filtering.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation


# MuJoCo / gear_sonic order.  pose_aa[:, 1:] = dof * corresponding hinge axis.
G1_MUJOCO_JOINT_AXES = np.asarray(
    [
        [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0],
        [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0],
        [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1],
        [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0],
        [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    ],
    dtype=np.float32,
)


def _key_for_relative_path(relative: Path) -> str:
    """Return a stable namespace-safe flat catalog key."""
    stem = relative.with_suffix("").as_posix().replace("/", "__")
    stem = re.sub(r"[^A-Za-z0-9._+-]+", "_", stem)
    return "amass_scalebfm__" + re.sub(r"_+", "_", stem).strip("_")


def _atomic_dump(value: object, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    joblib.dump(value, temporary)
    temporary.replace(path)


def _package_one(item: tuple[str, str, str, bool]) -> dict:
    source_s, relative_s, output_s, resume = item
    source = Path(source_s)
    output = Path(output_s)
    key = _key_for_relative_path(Path(relative_s))
    try:
        if output.is_file() and resume:
            loaded = joblib.load(output)
            if isinstance(loaded, dict) and key in loaded:
                return {"key": key, "source": str(source), "output": str(output), "status": "existing"}

        raw = joblib.load(source)
        required = {"root_pos", "root_rot", "dof_pos", "fps"}
        missing = sorted(required.difference(raw)) if isinstance(raw, dict) else sorted(required)
        if missing:
            raise ValueError(f"missing fields {missing}")
        root = np.asarray(raw["root_pos"], dtype=np.float32).copy()
        quat = np.asarray(raw["root_rot"], dtype=np.float32).copy()  # xyzw
        dof = np.asarray(raw["dof_pos"], dtype=np.float32).copy()
        if root.ndim != 2 or root.shape[1] != 3 or quat.shape != (len(root), 4) or dof.shape != (len(root), 29):
            raise ValueError(f"invalid shapes root={root.shape} quat={quat.shape} dof={dof.shape}")
        if len(root) < 2:
            raise ValueError("fewer than two frames")
        norms = np.linalg.norm(quat, axis=1, keepdims=True)
        if np.any(norms < 1e-6):
            raise ValueError("zero root quaternion")
        quat /= norms
        if not np.isfinite(root).all() or not np.isfinite(quat).all() or not np.isfinite(dof).all():
            raise ValueError("non-finite trajectory field")

        pose_aa = np.empty((len(root), 30, 3), dtype=np.float32)
        pose_aa[:, 0] = Rotation.from_quat(quat).as_rotvec().astype(np.float32)
        pose_aa[:, 1:] = dof[:, :, None] * G1_MUJOCO_JOINT_AXES[None]
        # Preserve the input timing; the motion loader interpolates as needed.
        payload = {
            "root_trans_offset": root,
            "root_rot": quat,
            "dof": dof,
            "pose_aa": pose_aa,
            "smpl_joints": np.zeros((len(root), 24, 3), dtype=np.float32),
            "fps": float(raw["fps"]),
            "source": "amass_scalebfm",
            "source_path": relative_s,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        _atomic_dump({key: payload}, output)
        return {
            "key": key, "source": str(source), "output": str(output), "status": "generated",
            "frames": int(len(root)), "fps": float(raw["fps"]),
        }
    except Exception as exc:  # preserve a usable catalog even with isolated corrupt clips
        return {"key": key, "source": str(source), "output": str(output), "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="nested retargeted PKL root")
    parser.add_argument("--output", type=Path, required=True, help="flat packaged MotionLib catalog")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source_root = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if output.exists() and not args.resume:
        raise FileExistsError(f"{output} exists; use --resume to continue")
    files = sorted(source_root.rglob("*.pkl"))
    if not files:
        raise RuntimeError(f"no .pkl files below {source_root}")
    output.mkdir(parents=True, exist_ok=True)
    work = [(str(path), path.relative_to(source_root).as_posix(), str(output / f"{_key_for_relative_path(path.relative_to(source_root))}.pkl"), args.resume) for path in files]
    print(f"[package-scalebfm] selected={len(work)} workers={args.workers} output={output}", flush=True)
    records = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for index, record in enumerate(executor.map(_package_one, work, chunksize=16), 1):
            records.append(record)
            if index % 200 == 0 or index == len(work):
                errors = sum(item["status"] == "error" for item in records)
                print(f"[package-scalebfm] {index}/{len(work)} errors={errors}", flush=True)
    records.sort(key=lambda item: item["key"])
    errors = [record for record in records if record["status"] == "error"]
    (output / "motion_keys.txt").write_text("\n".join(record["key"] for record in records if record["status"] != "error") + "\n", encoding="utf-8")
    (output / "packaging_manifest.json").write_text(json.dumps({"source": "amass_scalebfm", "input": str(source_root), "n_input": len(files), "n_packaged": len(records) - len(errors), "n_errors": len(errors), "records": records}, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise RuntimeError(f"packaging failed for {len(errors)} clips; see {output / 'packaging_manifest.json'}")


if __name__ == "__main__":
    main()
