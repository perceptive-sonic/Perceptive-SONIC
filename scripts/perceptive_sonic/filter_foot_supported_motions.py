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
# File: - scripts/perceptive_sonic/filter_foot_supported_motions.py
# Description:
#     Loosely filter BONES motions to remove non-foot-supported ground
#     actions.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Loosely filter BONES motions to remove non-foot-supported ground actions.

This intentionally does *not* filter by speed, travel, duration, leg activity,
pelvis height, or root-Z offset.  It rejects explicit crawl/kneel/lie/sit/roll/
hand-supported semantics.  Root pose is only used to disambiguate names that
already contain a floor/ground-action hint; leaning and stretching are kept.

The source library is never modified.  The output is a new directory of
absolute symlinks plus complete JSONL/JSON audit manifests.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np


# Match normalized underscore-delimited tokens/phrases, not arbitrary
# substrings: e.g. "willie" must not match "lie", and dance "stick_n_roll"
# must not be rejected merely because it contains the word roll.
_SEMANTIC_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("crawl", (r"crawl(?:ing|s|ed)?", r"army_crawl")),
    ("all_fours", (r"(?:on_)?all_fours", r"four_point")),
    ("kneel", (r"kneel(?:ing|s|ed)?",)),
    ("lie_prone_supine", (r"lying", r"lie_down", r"lay_down", r"prone", r"supine")),
    ("sit_seated", (r"sit(?:ting|s)?", r"seated")),
    ("push_up", (r"push_?up(?:s)?",)),
    ("plank", (r"plank",)),
    ("hand_head_support", (r"handstand", r"headstand", r"cartwheel")),
    ("ground_roll", (r"side_roll", r"forward_roll", r"backward_roll", r"combat_roll", r"shoulder_roll")),
    ("ground_acrobatics", (r"somersault", r"tumbling", r"tumble", r"burpee(?:s)?")),
    ("fall", (r"fall(?:ing|s|en)?", r"faint(?:ing|s|ed)?")),
    ("ground_getup", (r"getup", r"get_up", r"get_up_from_(?:the_)?ground", r"stand_up_from_(?:the_)?ground", r"stand_up_lying")),
)

# These phrases are highly suggestive but can be ambiguous in isolation.  They
# are rejected only when root orientation/height also indicates a ground pose.
_GROUND_CONTEXT = re.compile(
    r"(?:^|_)(?:floor|ground|ab_bicycle|scissor_kick|toe_touchers?|inchworm|"
    r"fetal_position|spread_out|balled_up|postmortem|toxic_gas_death|"
    r"flying_superman|swimming|fire_in_the_hole)(?:_|$)"
)


def _normalized_name(path: Path) -> str:
    name = path.stem.lower()
    name = re.sub(r"__a\d+$", "", name)
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return name


def _semantic_reason(name: str) -> str | None:
    for reason, patterns in _SEMANTIC_RULES:
        for pattern in patterns:
            if re.search(rf"(?:^|_)(?:{pattern})(?:_|$)", name):
                return f"semantic:{reason}"
    return None


def _extract_payload(data: object) -> tuple[str, dict]:
    if not isinstance(data, dict) or not data:
        raise ValueError("empty_or_non_dict")
    # Standard SONIC files are {motion_key: motion_dict}.  Accept a raw motion
    # dict too so the audit fails only on genuinely malformed input.
    if "root_rot" in data and "root_trans_offset" in data:
        return "", data
    if len(data) != 1:
        raise ValueError("ambiguous_outer_dict")
    key, payload = next(iter(data.items()))
    if not isinstance(payload, dict):
        raise ValueError("non_dict_payload")
    return str(key), payload


def _orientation_metrics(payload: dict) -> dict[str, float | int]:
    root_rot = np.asarray(payload.get("root_rot"), dtype=np.float64)
    root_pos = np.asarray(payload.get("root_trans_offset"), dtype=np.float64)
    if root_rot.ndim != 2 or root_rot.shape[1] != 4 or root_rot.shape[0] < 2:
        raise ValueError("bad_root_rot")
    if root_pos.ndim != 2 or root_pos.shape != (root_rot.shape[0], 3):
        raise ValueError("bad_root_trans_offset")
    if not np.isfinite(root_rot).all() or not np.isfinite(root_pos).all():
        raise ValueError("non_finite_root")

    # SONIC motion-lib root_rot is scipy/MuJoCo-style xyzw.  The world-Z
    # component of the body's local up vector is R[2,2] = 1-2(x^2+y^2).
    norm = np.linalg.norm(root_rot, axis=1)
    if np.any(norm < 1e-8):
        raise ValueError("zero_quaternion")
    q = root_rot / norm[:, None]
    up_z = 1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)
    z = root_pos[:, 2]
    return {
        "frames": int(root_rot.shape[0]),
        "root_up_z_p10": float(np.quantile(up_z, 0.10)),
        "root_up_z_median": float(np.median(up_z)),
        "root_tilt_fraction_up_z_lt_0_6": float(np.mean(up_z < 0.6)),
        # Recorded for auditing only; never used as a global rejection rule.
        "root_z_p10": float(np.quantile(z, 0.10)),
        "root_z_median": float(np.median(z)),
        "root_z_fraction_lt_0_5": float(np.mean(z < 0.5)),
    }


def evaluate_file(item: tuple[str, float]) -> dict:
    path_str, max_tilt_fraction = item
    path = Path(path_str)
    normalized = _normalized_name(path)
    semantic = _semantic_reason(normalized)
    try:
        data = joblib.load(path)
        key, payload = _extract_payload(data)
        metrics = _orientation_metrics(payload)
    except Exception as exc:  # noqa: BLE001
        return {
            "path": path_str,
            "key": path.stem,
            "normalized_name": normalized,
            "keep": False,
            "reason": f"invalid:{exc}",
            "metrics": None,
        }

    reason = semantic
    if reason is None and _GROUND_CONTEXT.search(normalized):
        tilted = metrics["root_tilt_fraction_up_z_lt_0_6"] >= max_tilt_fraction
        sustained_low = (
            metrics["root_z_median"] < 0.5
            and metrics["root_z_fraction_lt_0_5"] >= 0.6
        )
        if tilted or sustained_low:
            reason = "posture:name_context_confirms_ground_action"

    return {
        "path": path_str,
        "key": key or path.stem,
        "normalized_name": normalized,
        "keep": reason is None,
        "reason": reason or "keep:foot_supported_or_undetermined",
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--max-tilt-fraction", type=float, default=0.15)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = args.src.expanduser().resolve()
    dst = args.dst.expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)
    if dst.exists():
        raise FileExistsError(f"Output exists; use a new versioned directory: {dst}")
    if not 0.0 <= args.max_tilt_fraction <= 1.0:
        raise ValueError("--max-tilt-fraction must be in [0, 1]")

    files = sorted(src.rglob("*.pkl"))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise RuntimeError(f"No PKLs below {src}")
    print(f"[foot-filter] scanning {len(files)} files with {args.workers} workers", flush=True)
    work = ((str(path), args.max_tilt_fraction) for path in files)
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(evaluate_file, work, chunksize=64), 1):
            results.append(result)
            if index % 5000 == 0 or index == len(files):
                kept = sum(item["keep"] for item in results)
                print(f"[foot-filter] {index}/{len(files)} kept={kept}", flush=True)

    invalid = [item for item in results if item["reason"].startswith("invalid:")]
    if invalid:
        examples = "\n".join(f"  {x['path']}: {x['reason']}" for x in invalid[:10])
        raise RuntimeError(
            f"Found {len(invalid)} invalid source motions; refusing partial output:\n{examples}"
        )
    kept = [item for item in results if item["keep"]]
    reasons = Counter(item["reason"] for item in results if not item["keep"])
    summary = {
        "format_version": 1,
        "policy": (
            "loose foot-support filter: semantic ground-support exclusions plus pose confirmation "
            "for ground-context names; no speed/travel/duration/leg-activity/global-root-Z filter"
        ),
        "source": str(src),
        "output": str(dst),
        "total": len(results),
        "kept": len(kept),
        "rejected": len(results) - len(kept),
        "keep_ratio": len(kept) / len(results),
        "max_tilt_fraction": args.max_tilt_fraction,
        "reject_reasons": dict(reasons.most_common()),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        return

    dst.mkdir(parents=True)
    used: set[str] = set()
    for item in kept:
        source_path = Path(item["path"]).resolve()
        name = source_path.name
        if name in used:
            raise RuntimeError(f"Duplicate basename prevents safe MotionLib catalog: {name}")
        used.add(name)
        (dst / name).symlink_to(source_path)
    with (dst / "filter_manifest.jsonl").open("w", encoding="utf-8") as stream:
        for item in results:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    (dst / "filter_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
