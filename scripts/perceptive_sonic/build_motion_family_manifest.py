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
# File: - scripts/perceptive_sonic/build_motion_family_manifest.py
# Description:
#     Build an exclusive-family sidecar manifest for a motion-lib symlink
#     catalog.
#
# Version: 0.1.0
# Date: 2026-11-12


"""Build an exclusive-family sidecar manifest for a motion-lib symlink catalog."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


FAMILIES = (
    "normal_walk_jog_run",
    "turning_curved",
    "sideways_backward",
    "speed_stride_variation",
    "low_crouched",
    "asymmetric_injured",
    "obstacle_stair",
    "simple_jump_hop_leap",
    "grail_terrain",
)


def _tokens(path: Path) -> set[str]:
    return set(re.findall(r"[a-z]+", path.stem.lower()))


def classify_motion(path: Path) -> tuple[str, list[str], str]:
    """Return exclusive family, audit labels, and source for one resolved PKL."""
    text = path.stem.lower()
    tokens = _tokens(path)
    full = str(path)
    if "/GRAIL_Dataset/" in full:
        return "grail_terrain", ["grail_terrain"], "grail"
    source = "motiondecode" if "/MotionDecode/" in full else "bones"

    labels: list[str] = []
    is_environment = text.startswith("2.1.") or text.startswith("2.2.")
    if is_environment or bool(tokens & {"obstacle", "stair", "stairs", "curb"}):
        labels.append("obstacle_stair")
    if (
        bool(tokens & {"jump", "hop", "leap", "leaping", "bounce"})
        or "standing_long_jump" in text
        or "leaping_over" in text
    ) and "triple_jump" not in text:
        labels.append("simple_jump_hop_leap")
    if bool(tokens & {"crouch", "stoop", "squat"}) or any(
        phrase in text for phrase in ("low_height_walking", "variable_height_walking")
    ):
        labels.append("low_crouched")
    if bool(tokens & {"injured", "inj", "limp", "limping"}):
        labels.append("asymmetric_injured")
    if bool(tokens & {"sideway", "sideways", "backward", "backwards"}) or "lateral_walking" in text:
        labels.append("sideways_backward")
    if bool(tokens & {"turn", "pivot", "spin", "arc", "cw", "ccw"}) or "turning_in_place" in text:
        labels.append("turning_curved")
    if bool(tokens & {"fast", "slow", "pace", "stride", "max"}) or any(
        phrase in text
        for phrase in ("brisk_walking", "moderate_speed_running", "sprint_run")
    ):
        labels.append("speed_stride_variation")
    locomotion = bool(tokens & {"walk", "walking", "walks", "jog", "jogging", "run", "running", "sprint"})
    if locomotion:
        labels.append("normal_walk_jog_run")

    # Exclusive mixture priority: special terrain/dynamics/styles before normal locomotion.
    priority = (
        "obstacle_stair",
        "simple_jump_hop_leap",
        "low_crouched",
        "asymmetric_injured",
        "sideways_backward",
        "turning_curved",
        "speed_stride_variation",
        "normal_walk_jog_run",
    )
    family = next((name for name in priority if name in labels), "unclassified")
    return family, labels, source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = args.catalog.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    output = (args.output or root / "motion_family_manifest.json").expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output}")

    records: dict[str, dict] = {}
    family_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for link in sorted(root.rglob("*.pkl")):
        target = link.resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Broken motion link: {link}")
        key = link.stem
        if key in records:
            raise RuntimeError(f"Duplicate motion catalog key: {key}")
        family, labels, source = classify_motion(target)
        records[key] = {
            "family": family,
            "labels": labels,
            "source": source,
            "source_path": str(target),
        }
        family_counts[family] += 1
        source_counts[source] += 1

    payload = {
        "format_version": 1,
        "catalog_root": str(root),
        "classification": "exclusive priority family plus non-exclusive audit labels",
        "families": list(FAMILIES),
        "family_counts": dict(family_counts),
        "source_counts": dict(source_counts),
        "records": records,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
