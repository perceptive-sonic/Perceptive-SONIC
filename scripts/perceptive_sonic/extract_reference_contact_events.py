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
# File: - scripts/perceptive_sonic/extract_reference_contact_events.py
# Description:
#     Extract reference foot contact events for a motion catalog.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Extract reference foot contact events for a motion catalog.

The source motion PKLs are never modified.  Each catalog key receives one
compressed ``.npz`` sidecar containing 50 Hz sole trajectories, contact masks,
contact intervals, flight events, confidence, diagnostics, and O(1) per-frame
lookups.  Contact is inferred only from world-frame kinematic stationarity.

Use ``--catalog`` for the assembled train or test split. ``--resume`` continues
an interrupted extraction.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTACT_MODULE_PATH = (
    REPO_ROOT
    / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/utils/reference_contact_events.py"
)
CONTACT_SPEC = importlib.util.spec_from_file_location(
    "perceptive_sonic_reference_contact_events", CONTACT_MODULE_PATH
)
if CONTACT_SPEC is None or CONTACT_SPEC.loader is None:
    raise ImportError(f"cannot load contact extraction module: {CONTACT_MODULE_PATH}")
CONTACT_MODULE = importlib.util.module_from_spec(CONTACT_SPEC)
sys.modules[CONTACT_SPEC.name] = CONTACT_MODULE
CONTACT_SPEC.loader.exec_module(CONTACT_MODULE)
ContactExtractionConfig = CONTACT_MODULE.ContactExtractionConfig
extract_contact_events = CONTACT_MODULE.extract_contact_events
validate_contact_event_arrays = CONTACT_MODULE.validate_contact_event_arrays


DEFAULT_GEAR_ROOT = Path(os.environ.get("GEAR_SONIC_ROOT", "~/GR00T-WholeBodyControl"))
DEFAULT_MJCF = (
    DEFAULT_GEAR_ROOT
    / "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
)

_WORKER_FK = None
_WORKER_FOOT_IDS: tuple[int, int] | None = None
_WORKER_SOLE_OFFSETS: torch.Tensor | None = None


def _extract_payload(data: object) -> dict:
    if not isinstance(data, dict) or not data:
        raise ValueError("motion PKL is empty or not a dict")
    if "pose_aa" in data and "root_trans_offset" in data:
        return data
    if len(data) != 1:
        raise ValueError("motion PKL outer dict is ambiguous")
    payload = next(iter(data.values()))
    if not isinstance(payload, dict):
        raise ValueError("motion payload is not a dict")
    return payload


def _init_worker(
    gear_root_s: str, mjcf_s: str, sole_offsets: tuple[tuple[float, float, float], ...]
) -> None:
    global _WORKER_FK, _WORKER_FOOT_IDS, _WORKER_SOLE_OFFSETS
    gear_root = Path(gear_root_s)
    if str(gear_root) not in sys.path:
        sys.path.insert(0, str(gear_root))
    from gear_sonic.utils.motion_lib.torch_humanoid_batch import Humanoid_Batch

    torch.set_num_threads(1)
    mjcf = Path(mjcf_s)
    cfg = OmegaConf.create(
        {
            "asset": {
                "assetRoot": str(mjcf.parent) + "/",
                "assetFileName": mjcf.name,
            },
            "extend_config": [],
        }
    )
    _WORKER_FK = Humanoid_Batch(cfg, device=torch.device("cpu"))
    _WORKER_FOOT_IDS = (
        _WORKER_FK.body_names.index("left_ankle_roll_link"),
        _WORKER_FK.body_names.index("right_ankle_roll_link"),
    )
    _WORKER_SOLE_OFFSETS = torch.tensor(sole_offsets, dtype=torch.float32)


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _process_one(item: tuple[str, str, str, dict, bool]) -> dict:
    catalog_key, source_path_s, output_path_s, config_values, resume = item
    source_path = Path(source_path_s)
    output_path = Path(output_path_s)
    config = ContactExtractionConfig(**config_values)
    try:
        if output_path.is_file() and resume:
            with np.load(output_path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            validate_contact_event_arrays(arrays)
            return _record_for_arrays(
                catalog_key, source_path, output_path, arrays, status="existing"
            )

        payload = _extract_payload(joblib.load(source_path))
        pose = np.asarray(payload["pose_aa"], dtype=np.float32)
        trans = np.asarray(payload["root_trans_offset"], dtype=np.float32)
        source_fps = float(payload.get("fps", 30.0))
        if pose.ndim != 3 or pose.shape[1:] != (30, 3):
            raise ValueError(f"pose_aa must be (T,30,3), got {pose.shape}")
        if trans.shape != (pose.shape[0], 3):
            raise ValueError(f"root_trans_offset shape mismatch: {trans.shape}")
        if source_fps <= 0.0:
            raise ValueError(f"invalid source fps {source_fps}")

        if (
            _WORKER_FK is None
            or _WORKER_FOOT_IDS is None
            or _WORKER_SOLE_OFFSETS is None
        ):
            raise RuntimeError("FK worker was not initialized")
        with torch.no_grad():
            fk = _WORKER_FK.fk_batch(
                torch.from_numpy(pose)[None],
                torch.from_numpy(trans)[None],
                return_full=False,
                fps=source_fps,
                target_fps=config.target_fps,
                interpolate_data=True,
                use_parallel_fk=False,
            )
            foot_ids = torch.as_tensor(_WORKER_FOOT_IDS, dtype=torch.long)
            ankle_position = fk.global_translation[0, :, foot_ids]
            ankle_rotation = fk.global_rotation_mat[0, :, foot_ids]
            contact_points = ankle_position[:, :, None, :] + torch.einsum(
                "tfij,kj->tfki", ankle_rotation, _WORKER_SOLE_OFFSETS
            )
            sole_points_w = contact_points[:, :, 0].cpu().numpy()
            contact_points_w = contact_points.cpu().numpy()
            sole_rotation_w = ankle_rotation.cpu().numpy()

        arrays = extract_contact_events(
            sole_points_w,
            sole_rotation_w,
            config,
            contact_points_w=contact_points_w,
        )
        validate_contact_event_arrays(arrays)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_savez(output_path, arrays)
        record = _record_for_arrays(
            catalog_key, source_path, output_path, arrays, status="generated"
        )
        record["source_fps"] = source_fps
        record["source_frames"] = int(pose.shape[0])
        return record
    except Exception as exc:  # noqa: BLE001
        return {
            "catalog_key": catalog_key,
            "source_path": str(source_path),
            "sidecar_path": str(output_path),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _record_for_arrays(
    catalog_key: str,
    source_path: Path,
    output_path: Path,
    arrays: dict[str, np.ndarray],
    *,
    status: str,
) -> dict:
    stat = source_path.stat()
    contact = arrays["contact_mask"].astype(np.float32)
    event_foot = arrays["flight_event_foot"]
    confidence = arrays["flight_event_confidence"]
    ambiguous = arrays["flight_event_internal_contact_candidates"]
    duration = arrays["flight_event_duration_s"]
    return {
        "catalog_key": catalog_key,
        "source_path": str(source_path),
        "sidecar_path": str(output_path),
        "status": status,
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "target_fps": float(arrays["fps"]),
        "target_frames": int(arrays["num_frames"]),
        "left_contact_fraction": float(contact[:, 0].mean()),
        "right_contact_fraction": float(contact[:, 1].mean()),
        "double_flight_fraction": float(np.mean(contact.sum(axis=1) == 0)),
        "left_flight_events": int(np.sum(event_foot == 0)),
        "right_flight_events": int(np.sum(event_foot == 1)),
        "mean_event_confidence": float(confidence.mean()) if len(confidence) else 0.0,
        "ambiguous_flight_events": int(np.sum(ambiguous > 0)),
        "low_confidence_flight_events": int(np.sum(confidence < 0.5)),
        "mean_flight_duration_s": float(duration.mean()) if len(duration) else 0.0,
        "max_flight_duration_s": float(duration.max()) if len(duration) else 0.0,
    }


def _load_family_manifest(catalog: Path) -> dict[str, str]:
    path = catalog / "motion_family_manifest.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(key): str(record.get("family", "unknown"))
        for key, record in payload.get("records", {}).items()
    }


def _select_files(
    files: list[Path],
    *,
    catalog: Path,
    keys_file: Path | None,
    sample_per_family: int | None,
    limit: int | None,
    seed: int,
) -> tuple[list[Path], dict[str, str]]:
    by_key = {path.stem: path for path in files}
    families = _load_family_manifest(catalog)
    if keys_file is not None:
        keys = [
            line.strip() for line in keys_file.read_text(encoding="utf-8").splitlines()
        ]
        missing = sorted(set(keys) - by_key.keys())
        if missing:
            raise KeyError(
                f"keys file contains {len(missing)} unknown motions: {missing[:10]}"
            )
        selected = [by_key[key] for key in keys if key]
    elif sample_per_family is not None:
        grouped: dict[str, list[Path]] = defaultdict(list)
        for path in files:
            grouped[families.get(path.stem, "unknown")].append(path)
        rng = random.Random(seed)
        selected = []
        for family in sorted(grouped):
            candidates = grouped[family]
            rng.shuffle(candidates)
            selected.extend(candidates[:sample_per_family])
        selected.sort()
    else:
        selected = files
    if limit is not None:
        selected = selected[:limit]
    return selected, families


def _write_qa_plot(record: dict, family: str, plot_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/perceptive_sonic_matplotlib")
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # optional QA-only dependency
        raise SystemExit(
            "--plot-limit requires matplotlib; install it with "
            "`python -m pip install matplotlib`."
        ) from exc

    with np.load(record["sidecar_path"], allow_pickle=False) as archive:
        points = archive["sole_points_w"]
        speed = archive["linear_speed"]
        acceleration = archive["linear_acceleration"]
        contact = archive["contact_mask"].astype(bool)
        fps = float(archive["fps"])
        liftoff = archive["flight_event_liftoff_frame"]
        touchdown = archive["flight_event_touchdown_frame"]
        event_foot = archive["flight_event_foot"]
    time = np.arange(len(points)) / fps
    figure, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    colors = ("tab:blue", "tab:orange")
    for foot, name in enumerate(("left", "right")):
        axes[0].plot(time, speed[:, foot], color=colors[foot], label=f"{name} speed")
        axes[1].plot(
            time, acceleration[:, foot], color=colors[foot], label=f"{name} accel"
        )
        axes[2].plot(
            time, points[:, foot, 2], color=colors[foot], label=f"{name} sole z"
        )
        ymin, ymax = axes[2].get_ylim()
        axes[2].fill_between(
            time, ymin, ymax, where=contact[:, foot], color=colors[foot], alpha=0.12
        )
        for frame in liftoff[event_foot == foot]:
            axes[2].axvline(frame / fps, color=colors[foot], alpha=0.25, linestyle="--")
        for frame in touchdown[event_foot == foot]:
            axes[2].axvline(frame / fps, color=colors[foot], alpha=0.35, linestyle=":")
    axes[0].set_ylabel("speed m/s")
    axes[1].set_ylabel("accel m/s²")
    axes[2].set_ylabel("sole z m")
    axes[2].set_xlabel("time s")
    axes[0].legend(ncol=2)
    axes[2].legend(ncol=2)
    figure.suptitle(f"{family}: {record['catalog_key']}", fontsize=9)
    figure.tight_layout()
    plot_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_dir / f"{record['catalog_key']}.png", dpi=120)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--gear-root", type=Path, default=DEFAULT_GEAR_ROOT)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--keys-file", type=Path)
    parser.add_argument("--sample-per-family", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-dir", type=Path)
    parser.add_argument(
        "--plot-limit", type=int, default=0, help="QA plots to render; needs matplotlib."
    )
    parser.add_argument("--target-fps", type=float, default=50.0)
    parser.add_argument("--smoothing-window-s", type=float, default=0.10)
    parser.add_argument("--stationarity-window-s", type=float, default=0.10)
    parser.add_argument("--velocity-on", type=float, default=0.12)
    parser.add_argument("--acceleration-on", type=float, default=3.0)
    parser.add_argument("--stationary-radius", type=float, default=0.025)
    parser.add_argument("--velocity-off", type=float, default=0.22)
    parser.add_argument("--contact-on-s", type=float, default=0.06)
    parser.add_argument("--contact-off-s", type=float, default=0.06)
    parser.add_argument("--min-contact-s", type=float, default=0.06)
    parser.add_argument("--min-flight-s", type=float, default=0.08)
    parser.add_argument("--contact-point-window-s", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = args.catalog.expanduser().resolve()
    if not catalog.is_dir():
        raise FileNotFoundError(catalog)
    gear_root = args.gear_root.expanduser().resolve()
    mjcf = args.mjcf.expanduser().resolve()
    if not gear_root.is_dir() or not mjcf.is_file():
        raise FileNotFoundError(f"GEAR/MJCF missing: {gear_root}, {mjcf}")
    output = (
        (args.output or catalog / "reference_contact_events_v1").expanduser().resolve()
    )
    manifest = (
        (args.manifest or catalog / "reference_contact_events_manifest_v1.json")
        .expanduser()
        .resolve()
    )
    if output.exists() and not args.resume:
        raise FileExistsError(
            f"output exists; pass --resume to validate/continue: {output}"
        )
    if manifest.exists() and not args.resume:
        raise FileExistsError(f"manifest exists; pass --resume: {manifest}")

    config = ContactExtractionConfig(
        target_fps=args.target_fps,
        smoothing_window_s=args.smoothing_window_s,
        stationarity_window_s=args.stationarity_window_s,
        velocity_on_mps=args.velocity_on,
        acceleration_on_mps2=args.acceleration_on,
        stationary_radius_m=args.stationary_radius,
        velocity_off_mps=args.velocity_off,
        contact_on_s=args.contact_on_s,
        contact_off_s=args.contact_off_s,
        min_contact_s=args.min_contact_s,
        min_flight_s=args.min_flight_s,
        contact_point_window_s=args.contact_point_window_s,
    )
    config.validate()
    # Matches the current 9x4, 2-cm sole scanner footprint: center plus heel
    # and two forefoot corners.  Point 0 is the nominal sole-center trajectory.
    sole_offsets = (
        (0.035, 0.0, -0.035),
        (-0.045, 0.0, -0.035),
        (0.115, 0.030, -0.035),
        (0.115, -0.030, -0.035),
    )
    all_files = sorted(catalog.rglob("*.pkl"))
    selected, families = _select_files(
        all_files,
        catalog=catalog,
        keys_file=args.keys_file.expanduser().resolve() if args.keys_file else None,
        sample_per_family=args.sample_per_family,
        limit=args.limit,
        seed=args.seed,
    )
    if not selected:
        raise RuntimeError(f"no motion PKLs selected below {catalog}")
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"[reference-contact] selected={len(selected)}/{len(all_files)} workers={args.workers} "
        f"target_fps={config.target_fps} output={output}",
        flush=True,
    )

    work = [
        (
            path.stem,
            str(path.resolve()),
            str(output / f"{path.stem}.npz"),
            asdict(config),
            bool(args.resume),
        )
        for path in selected
    ]
    records: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        initializer=_init_worker,
        initargs=(str(gear_root), str(mjcf), sole_offsets),
    ) as executor:
        for index, record in enumerate(
            executor.map(_process_one, work, chunksize=4), 1
        ):
            records.append(record)
            if index % 100 == 0 or index == len(work):
                errors = sum(item["status"] == "error" for item in records)
                print(
                    f"[reference-contact] {index}/{len(work)} errors={errors}",
                    flush=True,
                )

    errors = [record for record in records if record["status"] == "error"]
    if errors:
        failure_manifest = manifest.with_suffix(".errors.json")
        failure_manifest.write_text(
            json.dumps(errors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        examples = "\n".join(
            f"  {record['catalog_key']}: {record['error']}" for record in errors[:20]
        )
        raise RuntimeError(
            f"{len(errors)}/{len(records)} motions failed; details={failure_manifest}\n{examples}"
        )

    family_counts = Counter(
        families.get(record["catalog_key"], "unknown") for record in records
    )
    status_counts = Counter(record["status"] for record in records)
    numeric_keys = (
        "left_contact_fraction",
        "right_contact_fraction",
        "double_flight_fraction",
        "left_flight_events",
        "right_flight_events",
        "mean_event_confidence",
        "ambiguous_flight_events",
        "low_confidence_flight_events",
        "mean_flight_duration_s",
        "max_flight_duration_s",
    )
    aggregate = {
        key: float(np.mean([record[key] for record in records])) for key in numeric_keys
    }
    records_by_family: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        records_by_family[families.get(record["catalog_key"], "unknown")].append(record)
    by_family = {
        family: {
            "count": len(items),
            **{
                key: float(np.mean([record[key] for record in items]))
                for key in numeric_keys
            },
        }
        for family, items in sorted(records_by_family.items())
    }
    # These are review queues, not hard rejection criteria.  They surface the
    # clips most likely to expose detector failures or genuinely unusual motion.
    outliers = {
        "no_complete_flight_event": [
            record["catalog_key"]
            for record in records
            if record["left_flight_events"] + record["right_flight_events"] == 0
        ],
        "high_double_flight_fraction": [
            record["catalog_key"]
            for record in records
            if record["double_flight_fraction"] > 0.20
        ],
        "low_mean_event_confidence": [
            record["catalog_key"]
            for record in records
            if record["left_flight_events"] + record["right_flight_events"] > 0
            and record["mean_event_confidence"] < 0.35
        ],
        "long_flight_event": [
            record["catalog_key"]
            for record in records
            if record["max_flight_duration_s"] > 1.50
        ],
        "ambiguous_merged_flight": [
            record["catalog_key"]
            for record in records
            if record["ambiguous_flight_events"] > 0
        ],
    }
    payload = {
        "format_version": 1,
        "schema": "per-motion compressed NPZ; numeric arrays only; allow_pickle=False",
        "detector": "world-velocity + world-acceleration + local stationarity core; velocity hysteresis; temporal cleanup",
        "catalog_root": str(catalog),
        "output_root": str(output),
        "mjcf": str(mjcf),
        "foot_links": ["left_ankle_roll_link", "right_ankle_roll_link"],
        "sole_contact_points_local": {
            "sole_center": list(sole_offsets[0]),
            "heel": list(sole_offsets[1]),
            "forefoot_left": list(sole_offsets[2]),
            "forefoot_right": list(sole_offsets[3]),
        },
        "config": asdict(config),
        "selection": {
            "total_catalog": len(all_files),
            "selected": len(selected),
            "sample_per_family": args.sample_per_family,
            "limit": args.limit,
            "seed": args.seed,
        },
        "status_counts": dict(status_counts),
        "family_counts": dict(family_counts),
        "aggregate": aggregate,
        "by_family": by_family,
        "qa_review_queues": outliers,
        "runtime_contract": {
            "frame_domain": "MotionLib target_fps=50 after the same Humanoid_Batch interpolation",
            "swing_curve": "sole_points_w[liftoff_frame:touchdown_frame+1, foot]",
            "augmentation_warning": "freeze-frame or temporal motion augmentation must transform sidecars identically or be disabled",
        },
        "records": {record["catalog_key"]: record for record in records},
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.plot_limit > 0:
        plot_dir = (
            args.plot_dir.expanduser().resolve()
            if args.plot_dir
            else output / "qa_plots"
        )
        # Round-robin families so a small plot budget does not inherit lexical
        # catalog ordering and accidentally inspect just one motion family.
        plot_records: list[dict] = []
        family_queues = {
            family: list(items) for family, items in sorted(records_by_family.items())
        }
        while len(plot_records) < min(args.plot_limit, len(records)):
            progressed = False
            for items in family_queues.values():
                if items and len(plot_records) < args.plot_limit:
                    plot_records.append(items.pop(0))
                    progressed = True
            if not progressed:
                break
        for record in plot_records:
            _write_qa_plot(
                record, families.get(record["catalog_key"], "unknown"), plot_dir
            )
        print(
            f"[reference-contact] QA plots={min(args.plot_limit, len(records))} at {plot_dir}"
        )
    console_payload = {key: value for key, value in payload.items() if key != "records"}
    console_payload["qa_review_queues"] = {
        key: len(values) for key, values in outliers.items()
    }
    print(json.dumps(console_payload, indent=2))


if __name__ == "__main__":
    main()
