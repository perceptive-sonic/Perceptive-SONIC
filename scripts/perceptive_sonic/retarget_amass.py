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
# File: - scripts/perceptive_sonic/retarget_amass.py
# Description:
#     Retarget AMASS SMPL-X motions to the G1 format used by this project.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Retarget AMASS SMPL-X motions to the G1 format used by this project."""

from __future__ import annotations

import argparse
import os
import re
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from queue import Queue

import joblib
from loguru import logger
from omegaconf import OmegaConf
from unitree_rl_lab import retarget
from unitree_rl_lab.retarget.formatter.kinematic_formatter import KinematicFormatter
from unitree_rl_lab.retarget.loader.amass_loader import AmassLoader
from unitree_rl_lab.retarget.retargeter.gmr_retargeter import GmrRetargeter
from unitree_rl_lab.retarget.utils.multi_process import (
    initialize_worker,
    process_single_item,
    producer,
)

PACKAGE = Path(retarget.__file__).resolve().parent
CONFIG = PACKAGE / "config"
ROBOT_XML = PACKAGE / "assets/unitree_g1/g1_mocap_29dof.xml"


def prepare_robot_xml(sonic_root: Path, destination: Path) -> Path:
    """Point the original G1 model at byte-identical SONIC mesh assets."""
    meshes = sonic_root / "gear_sonic/data/assets/robot_description/meshes/g1"
    if not meshes.is_dir():
        raise FileNotFoundError(f"GEAR-SONIC G1 meshes not found: {meshes}")
    source = ROBOT_XML.read_text()
    names = set(re.findall(r'<mesh\s+name="[^"]+"\s+file="([^"]+)"', source))
    missing = [name for name in sorted(names) if not (meshes / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing G1 meshes: {missing}")
    destination.write_text(source.replace('meshdir="meshes"', f'meshdir="{meshes}"'))
    return destination


def make_configs(
    output: Path,
    body_models: Path,
    robot_xml: Path,
    iterations: int,
    optimized_shape: bool,
):
    """Build the upstream AMASS + GMR + kinematic formatter settings."""
    robot = OmegaConf.create(
        {
            "robot_type": "unitree_g1",
            "robot_xml_path": str(robot_xml),
            "robot_base": "pelvis",
            "robot_root_height": 0.79,
            "robot_total_height": 1.32,
            "viewer_cam_dist": 2.0,
        }
    )
    loader = OmegaConf.create(
        {
            "loader_type": "amass",
            "data_format": ".npz",
            "overwrite": False,
            "target_fps": 30,
            "output_dir": str(output),
            "robot": robot,
            "body_model_path": str(body_models),
            "exclude_content": [],
            "use_optimized_shape": optimized_shape,
            "optim_iterations": iterations,
            "optim_joint_matches": str(
                CONFIG / "correspondence/optim_shape/amass_to_unitree_g1.yaml"
            ),
        }
    )
    solver = OmegaConf.create(
        {
            "retargeter_type": "gmr",
            "robot": robot,
            "viewer": {
                "enable_viewer": False,
                "record_video": False,
                "camera_follow": True,
                "rate_limit": True,
            },
            "solver": "daqp",
            "damping": 0.5,
            "use_velocity_limit": False,
            "ik_config": str(CONFIG / "correspondence/gmr/amass_to_unitree_g1.yaml"),
        }
    )
    formatter = OmegaConf.create(
        {
            "formatter_type": "kinematic",
            "robot": robot,
            "quat_order": "xyzw",
            "kinematic_model_device": "cpu",
            "height_adjust": True,
            "root_offset": False,
        }
    )
    return loader, solver, formatter


def retarget_sequential(loader: AmassLoader, solver_cfg, formatter_cfg):
    solver = GmrRetargeter(solver_cfg)
    formatter = KinematicFormatter(formatter_cfg)
    for save_path, frames, extras in loader:
        solver.update(extras)
        result = formatter.format(solver.retarget(frames), extras)
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(result, save_path)
        logger.info(f"Retargeted motion saved to {save_path}")
    solver.finish()


def retarget_parallel(loader: AmassLoader, solver_cfg, formatter_cfg, workers: int):
    import multiprocessing as mp

    queue = Queue(maxsize=workers)
    producer_thread = threading.Thread(
        target=producer, args=(loader, queue), daemon=True
    )
    producer_thread.start()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=initialize_worker,
        initargs=(solver_cfg, formatter_cfg),
    ) as executor:
        futures = set()
        active = True
        while active or futures:
            while active and len(futures) < workers * 2:
                item = queue.get()
                if item is None:
                    active = False
                    break
                futures.add(executor.submit(process_single_item, item))
            if futures:
                completed, futures = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    future.result()
    producer_thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="AMASS SMPL-X NPZ file or directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Retargeted G1 PKL directory"
    )
    parser.add_argument(
        "--smplx-models",
        type=Path,
        required=True,
        help="Licensed SMPL-X body-model root",
    )
    parser.add_argument(
        "--sonic-root", type=Path, default=os.environ.get("GEAR_SONIC_ROOT")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--optim-iterations", type=int, default=6000)
    parser.add_argument("--disable-shape-optimization", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="Process only the first N motions for a smoke test"
    )
    args = parser.parse_args()

    if args.sonic_root is None:
        parser.error("Set --sonic-root or GEAR_SONIC_ROOT")
    if args.workers < 1 or args.optim_iterations < 0:
        parser.error("--workers must be positive and --optim-iterations non-negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    input_path = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    body_models = args.smplx_models.expanduser().resolve()
    if not input_path.exists() or not body_models.is_dir():
        raise FileNotFoundError(
            f"AMASS input or SMPL-X model root missing: {input_path}, {body_models}"
        )
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="perceptive_sonic_retarget_") as scratch:
        xml = prepare_robot_xml(
            args.sonic_root.expanduser().resolve(), Path(scratch) / "g1_mocap_29dof.xml"
        )
        loader_cfg, solver_cfg, formatter_cfg = make_configs(
            output,
            body_models,
            xml,
            args.optim_iterations,
            not args.disable_shape_optimization,
        )
        loader_cfg.overwrite = args.overwrite
        loader = AmassLoader(loader_cfg)
        loader.load(str(input_path))
        if args.limit is not None:
            loader.data_list = loader.data_list[: args.limit]
            loader.data_num = len(loader.data_list)
        if loader.data_num == 0:
            logger.warning("No AMASS motions found")
            return
        if args.workers < 2:
            retarget_sequential(loader, solver_cfg, formatter_cfg)
        else:
            retarget_parallel(
                loader, solver_cfg, formatter_cfg, min(args.workers, loader.data_num)
            )


if __name__ == "__main__":
    main()
