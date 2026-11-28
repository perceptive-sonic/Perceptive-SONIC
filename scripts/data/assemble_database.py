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
# File: - scripts/data/assemble_database.py
# Description:
#     Assemble the released motion database from converted public sources.
#
# Version: 0.1.0
# Date: 2026-11-12

"""Assemble the released motion database from converted public sources.

The checked-in manifest fixes every key, source, split, and motion family.
The source roots contain SONIC-compatible G1 motion PKLs. Contact sidecars
are generated separately by extract_reference_contact_events.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[2] / "configs/database/sources.jsonl"
CHECKSUMS = MANIFEST.with_name("SHA256SUMS")
EXPECTED = {"train": 18562, "test": 7889}


def records() -> list[dict]:
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line]
    for split, expected in EXPECTED.items():
        keys = [row["key"] for row in rows if row["split"] == split]
        if len(keys) != expected or len(set(keys)) != expected:
            raise ValueError(f"invalid {split} membership: {len(keys)}")
    return rows


def index_source(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    index = {}
    for path in root.rglob("*.pkl"):
        if path.stem in index and path.resolve() != index[path.stem].resolve():
            raise ValueError(f"duplicate motion key {path.stem} in {root}")
        index[path.stem] = path.resolve()
    return index


def verify(output: Path, rows: list[dict], *, require_contacts: bool) -> None:
    for split, expected in EXPECTED.items():
        folder = output / split
        found = {path.stem for path in folder.glob("*.pkl")}
        wanted = {row["key"] for row in rows if row["split"] == split}
        if found != wanted:
            raise ValueError(f"{split}: missing={len(wanted-found)} extra={len(found-wanted)}")
        broken = [path.name for path in folder.glob("*.pkl") if not path.is_file()]
        if broken:
            raise FileNotFoundError(f"{split}: broken files: {broken[:5]}")
        if require_contacts:
            sidecars = folder / "reference_contact_events_v1"
            found_contacts = {path.stem for path in sidecars.glob("*.npz")}
            if found_contacts != wanted:
                raise ValueError(f"{split}: contact sidecars missing={len(wanted-found_contacts)}")
            broken_contacts = [path.name for path in sidecars.glob("*.npz") if not path.is_file()]
            if broken_contacts:
                raise FileNotFoundError(f"{split}: broken contact sidecars: {broken_contacts[:5]}")
            payload = json.loads((folder / "reference_contact_events_manifest_v1.json").read_text())
            if set(payload["records"]) != wanted:
                raise ValueError(f"{split}: contact manifest keys differ")
        print(f"{split}: {expected} motions, contacts={'verified' if require_contacts else 'pending'}")


def verify_hashes(output: Path) -> None:
    count = 0
    for line in CHECKSUMS.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = output / relative
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {relative}")
        count += 1
    print(f"SHA256 verified: {count} BONES-SEED and MotionDecode motion and contact files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bones", type=Path)
    parser.add_argument("--bones-filtered", type=Path, help="Original filtered BONES files for collision-resolved keys")
    parser.add_argument("--motiondecode", type=Path)
    parser.add_argument("--amass", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copy", action="store_true", help="Copy files rather than link to source roots")
    parser.add_argument("--verify", action="store_true", help="Validate an existing database")
    parser.add_argument("--require-contacts", action="store_true")
    parser.add_argument(
        "--check-hashes", action="store_true",
        help="Check BONES-SEED and MotionDecode files against the release checksums",
    )
    args = parser.parse_args()
    rows = records()
    output = args.output.expanduser().resolve()
    if args.verify:
        verify(output, rows, require_contacts=args.require_contacts or args.check_hashes)
        if args.check_hashes:
            verify_hashes(output)
        return
    if output.exists():
        raise FileExistsError(output)
    if any(value is None for value in (args.bones, args.bones_filtered, args.motiondecode, args.amass)):
        parser.error("--bones, --bones-filtered, --motiondecode, and --amass are required when assembling")

    roots = {
        "bones": args.bones.expanduser().resolve(),
        "bones_filtered": args.bones_filtered.expanduser().resolve(),
        "motiondecode": args.motiondecode.expanduser().resolve(),
        "amass_scalebfm": args.amass.expanduser().resolve(),
    }
    indexes = {name: index_source(root) for name, root in roots.items() if name != "bones_filtered"}

    def source_path(row: dict) -> Path:
        if "source_relative_path" in row:
            root = roots[row["source_root"]]
            path = (root / row["source_relative_path"]).resolve()
            if root not in path.parents:
                raise ValueError(f"source path escapes {root}: {path}")
            return path
        return indexes[row["source"]].get(row["key"], roots[row["source"]] / f"{row['key']}.pkl")

    missing = [row for row in rows if not source_path(row).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} motions missing from converted sources; examples={missing[:5]}")

    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        for split in EXPECTED:
            folder = temporary / split
            folder.mkdir(parents=True)
            family_rows = {}
            for row in (item for item in rows if item["split"] == split):
                source = source_path(row)
                destination = folder / f"{row['key']}.pkl"
                if args.copy:
                    shutil.copyfile(source, destination)
                else:
                    destination.symlink_to(os.path.relpath(source, folder))
                family_rows[row["key"]] = {
                    "family": row["family"], "labels": row["labels"],
                    "source": row["source"], "source_path": str(source),
                }
            (folder / "motion_family_manifest.json").write_text(
                json.dumps({
                    "format_version": 1, "catalog_root": str(output / split),
                    "runtime_auto_discovery": False,
                    "family_counts": dict(Counter(r["family"] for r in family_rows.values())),
                    "source_counts": dict(Counter(r["source"] for r in family_rows.values())),
                    "records": family_rows,
                }, indent=2) + "\n"
            )
            (temporary / f"{split}_motion_keys.txt").write_text(
                "".join(f"{key}\n" for key in sorted(family_rows))
            )
        temporary.rename(output)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    verify(output, rows, require_contacts=False)


if __name__ == "__main__":
    main()
