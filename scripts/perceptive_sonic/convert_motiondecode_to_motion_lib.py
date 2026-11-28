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
# File: - scripts/perceptive_sonic/convert_motiondecode_to_motion_lib.py
# Description:
#     Convert MotionDecode Unitree G1 CSV files to GEAR-SONIC motion_lib
#     PKLs.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Convert MotionDecode Unitree G1 CSV files to GEAR-SONIC motion_lib PKLs.

MotionDecode stores 120 Hz trajectories as root position in metres, root
quaternion in wxyz order, and 29 G1 joint angles in radians.  GEAR-SONIC expects
one joblib file per motion containing ``root_trans_offset``, ``pose_aa``, ``dof``,
``root_rot`` (xyzw), ``smpl_joints``, and ``fps``.
"""

from __future__ import annotations

import argparse
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation


DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# MuJoCo G1 29-DoF axes used by GEAR-SONIC's g1_29dof_rev_1_0.xml.
DOF_AXIS = np.asarray(
    [
        [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0],
        [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0],
        [0, 0, 1], [1, 0, 0], [0, 1, 0],
        [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0],
        [0, 1, 0], [0, 0, 1],
        [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0],
        [0, 1, 0], [0, 0, 1],
    ],
    dtype=np.float32,
)

ROOT_COLUMNS = (
    "root_pos_x(m)", "root_pos_y(m)", "root_pos_z(m)",
    "root_rot_w", "root_rot_x", "root_rot_y", "root_rot_z",
)
DOF_COLUMNS = tuple(f"dof_{name}(rad)" for name in DOF_NAMES)
EXPECTED_COLUMNS = ROOT_COLUMNS + DOF_COLUMNS


def validate_mjcf(mjcf_path: Path) -> None:
    """Fail if this converter's DOF semantics differ from the target G1 MJCF."""
    root = ET.parse(mjcf_path).getroot()
    motors = [node.attrib["joint"] for node in root.findall(".//actuator/motor")]
    if tuple(motors) != DOF_NAMES:
        mismatch = next(
            (
                i,
                DOF_NAMES[i] if i < len(DOF_NAMES) else None,
                motors[i] if i < len(motors) else None,
            )
            for i in range(max(len(DOF_NAMES), len(motors)))
            if i >= len(DOF_NAMES) or i >= len(motors) or DOF_NAMES[i] != motors[i]
        )
        raise ValueError(
            f"MJCF actuator order does not match MotionDecode at index {mismatch[0]}: "
            f"converter={mismatch[1]!r}, mjcf={mismatch[2]!r}"
        )

    joints = {
        node.attrib["name"]: node
        for node in root.findall(".//joint")
        if "name" in node.attrib
    }
    for index, (name, expected_axis) in enumerate(zip(DOF_NAMES, DOF_AXIS, strict=True)):
        if name not in joints:
            raise ValueError(f"MJCF is missing actuator joint {name!r}")
        actual_axis = np.fromstring(joints[name].attrib.get("axis", "0 0 1"), sep=" ")
        if actual_axis.shape != (3,) or not np.allclose(actual_axis, expected_axis):
            raise ValueError(
                f"MJCF axis mismatch at DOF {index} ({name}): "
                f"converter={expected_axis.tolist()}, mjcf={actual_axis.tolist()}"
            )
    print(f"MJCF audit passed: 29 actuator names/order/axes match {mjcf_path}")


def _motion_key(csv_path: Path, input_root: Path) -> str:
    """Build a globally unique key because MotionLib indexes files by basename."""
    relative = csv_path.relative_to(input_root).with_suffix("")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "__".join(relative.parts))


def _convert_one(
    csv_path_s: str,
    input_root_s: str,
    output_root_s: str,
    source_fps: int,
    target_fps: int,
    rebase_xy: bool,
) -> tuple[str, int, str | None]:
    csv_path = Path(csv_path_s)
    input_root = Path(input_root_s)
    output_root = Path(output_root_s)
    key = _motion_key(csv_path, input_root)
    output_path = output_root / f"{key}.pkl"
    if output_path.is_file():
        return key, 0, None

    try:
        with csv_path.open("r", encoding="utf-8-sig") as stream:
            columns = tuple(stream.readline().strip().split(","))
        if columns != EXPECTED_COLUMNS:
            missing = sorted(set(EXPECTED_COLUMNS) - set(columns))
            extra = sorted(set(columns) - set(EXPECTED_COLUMNS))
            raise ValueError(f"unexpected columns; missing={missing}, extra={extra}")

        values = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
        values = np.atleast_2d(values)
        if values.shape[1] != len(EXPECTED_COLUMNS) or values.shape[0] < 2:
            raise ValueError(f"invalid data shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("contains NaN or Inf")

        stride = source_fps // target_fps
        values = values[::stride]
        root_trans = values[:, :3].copy()
        if rebase_xy:
            root_trans[:, :2] -= root_trans[0, :2]

        root_quat_wxyz = values[:, 3:7].copy()
        norms = np.linalg.norm(root_quat_wxyz, axis=1, keepdims=True)
        if np.any(norms < 1.0e-6):
            raise ValueError("contains a zero root quaternion")
        root_quat_wxyz /= norms
        root_quat_xyzw = root_quat_wxyz[:, [1, 2, 3, 0]]

        dof = values[:, 7:].copy()
        pose_aa = np.zeros((len(values), 30, 3), dtype=np.float32)
        pose_aa[:, 0] = Rotation.from_quat(root_quat_xyzw).as_rotvec().astype(np.float32)
        pose_aa[:, 1:] = DOF_AXIS[None] * dof[:, :, None]

        entry = {
            "root_trans_offset": root_trans.astype(np.float32),
            "pose_aa": pose_aa,
            "dof": dof.astype(np.float32),
            "root_rot": root_quat_xyzw.astype(np.float32),
            "smpl_joints": np.zeros((len(values), 24, 3), dtype=np.float32),
            "fps": target_fps,
        }
        output_root.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(f".pkl.tmp.{os.getpid()}")
        joblib.dump({key: entry}, temporary, compress=True)
        temporary.replace(output_path)
        return key, len(values), None
    except Exception as exc:  # noqa: BLE001
        return key, 0, f"{csv_path}: {exc}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="MotionDecode samples directory")
    parser.add_argument("--output", type=Path, required=True, help="Output robot motion_lib directory")
    parser.add_argument("--source-fps", type=int, default=120)
    parser.add_argument("--target-fps", type=int, default=30)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--mjcf",
        type=Path,
        help="Optional g1_29dof_rev_1_0.xml; strictly audit actuator order and axes",
    )
    parser.add_argument(
        "--keep-absolute-xy",
        action="store_true",
        help="Do not subtract each clip's initial XY position (not recommended for Isaac env origins)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(input_root)
    if args.source_fps <= 0 or args.target_fps <= 0:
        raise ValueError("FPS values must be positive")
    if args.source_fps % args.target_fps:
        raise ValueError("source FPS must be an integer multiple of target FPS")
    if args.mjcf is not None:
        validate_mjcf(args.mjcf.expanduser().resolve())

    csv_files = sorted(input_root.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files below {input_root}")
    print(f"Converting {len(csv_files)} CSVs: {args.source_fps} Hz -> {args.target_fps} Hz")

    converted = skipped = failed = frames = 0
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(
                _convert_one,
                str(path), str(input_root), str(output_root),
                args.source_fps, args.target_fps, not args.keep_absolute_xy,
            )
            for path in csv_files
        ]
        for future in as_completed(futures):
            _key, count, error = future.result()
            if error:
                failed += 1
                errors.append(error)
            elif count:
                converted += 1
                frames += count
            else:
                skipped += 1

    print(
        f"Done: converted={converted}, skipped={skipped}, failed={failed}, "
        f"output_frames={frames}, output={output_root}"
    )
    if errors:
        print("\n".join(f"ERROR: {error}" for error in errors[:20]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
