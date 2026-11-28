#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Download AMASS SMPL-X motion archives from the official AMASS server."""

from __future__ import annotations

import argparse
import bz2
import getpass
import os
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


BASE_URL = "https://download.is.tue.mpg.de/download.php"

# AMASS provides most subsets as neutral archives and some as gender-specific archives.
SMPLX_DATASETS = {
    "ACCAD": "amass_per_dataset/smplx/neutral/mosh_results/ACCAD.tar.bz2",
    "BMLmovi": "amass_per_dataset/smplx/neutral/mosh_results/BMLmovi.tar.bz2",
    "BMLrub": "amass_per_dataset/smplx/neutral/mosh_results/BMLrub.tar.bz2",
    "CMU": "amass_per_dataset/smplx/neutral/mosh_results/CMU.tar.bz2",
    "CNRS": "amass_per_dataset/smplx/neutral/mosh_results/CNRS.tar.bz2",
    "DanceDB": "amass_per_dataset/smplx/gender_specific/mosh_results/DanceDB.tar.bz2",
    "DFaust": "amass_per_dataset/smplx/neutral/mosh_results/DFaust.tar.bz2",
    "EKUT": "amass_per_dataset/smplx/neutral/mosh_results/EKUT.tar.bz2",
    "EyesJapanDataset": "amass_per_dataset/smplx/neutral/mosh_results/EyesJapanDataset.tar.bz2",
    "GRAB": "amass_per_dataset/smplx/neutral/mosh_results/GRAB.tar.bz2",
    "HDM05": "amass_per_dataset/smplx/neutral/mosh_results/HDM05.tar.bz2",
    "HUMAN4D": "amass_per_dataset/smplx/gender_specific/mosh_results/HUMAN4D.tar.bz2",
    "HumanEva": "amass_per_dataset/smplx/neutral/mosh_results/HumanEva.tar.bz2",
    "KIT": "amass_per_dataset/smplx/neutral/mosh_results/KIT.tar.bz2",
    "MoSh": "amass_per_dataset/smplx/neutral/mosh_results/MoSh.tar.bz2",
    "PosePrior": "amass_per_dataset/smplx/neutral/mosh_results/PosePrior.tar.bz2",
    "SFU": "amass_per_dataset/smplx/neutral/mosh_results/SFU.tar.bz2",
    "SOMA": "amass_per_dataset/smplx/neutral/mosh_results/SOMA.tar.bz2",
    "SSM": "amass_per_dataset/smplx/neutral/mosh_results/SSM.tar.bz2",
    "TCDHands": "amass_per_dataset/smplx/neutral/mosh_results/TCDHands.tar.bz2",
    "TotalCapture": "amass_per_dataset/smplx/neutral/mosh_results/TotalCapture.tar.bz2",
    "Transitions": "amass_per_dataset/smplx/neutral/mosh_results/Transitions.tar.bz2",
    "WEIZMANN": "amass_per_dataset/smplx/neutral/mosh_results/WEIZMANN.tar.bz2",
}

RECOMMENDED = [
    "CMU",
    "BMLrub",
    "KIT",
    "Transitions",
    "TotalCapture",
    "ACCAD",
    "HDM05",
]


def human_bytes(n: int | None) -> str:
    if n is None:
        return "?"
    x = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if x < 1024.0 or unit == "TiB":
            return f"{x:.1f} {unit}"
        x /= 1024.0
    return f"{x:.1f} TiB"


def build_opener(no_proxy: bool) -> urllib.request.OpenerDirector:
    handlers = []
    if no_proxy:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", "Mozilla/5.0 AMASS-downloader/1.0")]
    return opener


def archive_ok(path: Path) -> bool:
    """Read the tar structure and verify the bzip2 stream through its end."""
    try:
        with bz2.open(path) as compressed:
            with tarfile.open(fileobj=compressed, mode="r|") as archive:
                for _ in archive:
                    pass
            while compressed.read(1024 * 1024):
                pass
        return True
    except (tarfile.TarError, OSError, EOFError):
        return False


def download_one(
    opener: urllib.request.OpenerDirector,
    username: str,
    password: str,
    name: str,
    sfile: str,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.tar.bz2"
    part_path = out_dir / f"{name}.tar.bz2.part"
    if out_path.is_file() and archive_ok(out_path):
        print(f"[{name}] reusing verified archive {out_path}")
        return out_path

    query = urllib.parse.urlencode(
        {"domain": "amass", "resume": "1", "sfile": sfile}
    )
    url = f"{BASE_URL}?{query}"

    # Form-encode credentials correctly, including special characters.
    post_data = urllib.parse.urlencode(
        {"username": username, "password": password}
    ).encode("utf-8")

    existing = part_path.stat().st_size if part_path.exists() else 0
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Referer": "https://amass.is.tue.mpg.de/",
    }
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, data=post_data, headers=headers, method="POST")

    print(f"\n[{name}] requesting official AMASS archive")
    if existing:
        print(f"[{name}] local partial: {human_bytes(existing)}; trying resume")

    try:
        resp = opener.open(req, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise RuntimeError(
                f"[{name}] HTTP 401 Unauthorized.\n"
                "Use the credentials that log in to https://amass.is.tue.mpg.de/ .\n"
                "If those credentials work in the browser, retry once with --no-proxy "
                "to determine whether your HTTP proxy is interfering."
            ) from e
        if e.code == 416 and part_path.exists():
            print(f"[{name}] server says range is complete; verifying local archive...")
            if archive_ok(part_path):
                part_path.replace(out_path)
                return out_path
        raise RuntimeError(f"[{name}] HTTP error {e.code}: {e.reason}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"[{name}] network error: {e.reason}") from e

    status = resp.status
    content_type = (resp.headers.get("Content-Type") or "").lower()
    content_length = resp.headers.get("Content-Length")

    # Some auth failures may return an HTML login/error page.
    if "text/html" in content_type:
        resp.close()
        raise RuntimeError(
            f"[{name}] server returned HTML instead of an archive. "
            "Check your AMASS account and dataset access."
        )

    append = status == 206
    if append and not (resp.headers.get("Content-Range") or "").startswith(f"bytes {existing}-"):
        resp.close()
        raise RuntimeError(f"[{name}] server returned an unexpected byte range")
    if existing > 0 and not append:
        print(f"[{name}] server did not honor Range; restarting this file")
        existing = 0

    total_remaining = int(content_length) if content_length and content_length.isdigit() else None
    expected_total = (existing + total_remaining) if total_remaining is not None else None
    mode = "ab" if append else "wb"

    received = existing
    last_report = -1
    with resp, part_path.open(mode) as f:
        while True:
            chunk = resp.read(8 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            received += len(chunk)
            # Coarse progress to avoid excessive terminal output.
            if expected_total:
                pct = int(received * 100 / expected_total)
                if pct // 5 != last_report:
                    last_report = pct // 5
                    print(
                        f"[{name}] {pct:3d}%  "
                        f"{human_bytes(received)} / {human_bytes(expected_total)}"
                    )
            else:
                mb = received // (256 * 1024 * 1024)
                if mb != last_report:
                    last_report = mb
                    print(f"[{name}] received {human_bytes(received)}")

    print(f"[{name}] download finished: {human_bytes(received)}")
    if expected_total is not None and received != expected_total:
        raise RuntimeError(f"[{name}] incomplete download. Run the same command to retry.")
    print(f"[{name}] verifying tar.bz2 integrity...")
    if not archive_ok(part_path):
        raise RuntimeError(
            f"[{name}] downloaded file is not a valid complete tar.bz2 archive: {part_path}"
        )

    part_path.replace(out_path)
    print(f"[{name}] OK -> {out_path}")
    return out_path


def extract_one(archive: Path, extract_root: Path) -> None:
    print(f"[{archive.stem}] extracting...")
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(extract_root, filter="data")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Parent output directory for downloaded and extracted files",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(SMPLX_DATASETS),
        help="Dataset names to download",
    )
    g.add_argument(
        "--all",
        action="store_true",
        help="Download all SMPL-X datasets listed in this script",
    )
    p.add_argument(
        "--extract",
        action="store_true",
        help="Extract each successfully verified archive",
    )
    p.add_argument(
        "--delete-archives",
        action="store_true",
        help="Delete .tar.bz2 after successful extraction",
    )
    p.add_argument(
        "--no-proxy",
        action="store_true",
        help="Ignore HTTP(S)_PROXY environment variables",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_parent = args.output.expanduser().resolve()
    archive_dir = out_parent / "archives_smplx"
    extract_dir = out_parent / "AMASS_original_smplx"

    if args.all:
        datasets = list(SMPLX_DATASETS)
    elif args.datasets:
        datasets = args.datasets
    else:
        datasets = RECOMMENDED

    print("AMASS official SMPL-X downloader")
    print(f"Output parent : {out_parent}")
    print(f"Datasets      : {', '.join(datasets)}")
    print(f"Proxy mode    : {'disabled' if args.no_proxy else 'use environment settings'}")
    username = os.environ.get("AMASS_USERNAME", "").strip()
    password = os.environ.get("AMASS_PASSWORD", "")
    if username and password:
        print("Using AMASS credentials from environment.")
    else:
        print("\nUse your AMASS website account:")
        print("https://amass.is.tue.mpg.de/")
        username = input("AMASS email: ").strip()
        password = getpass.getpass("AMASS password: ")

    if not username or not password:
        print("Empty username/password; aborting.", file=sys.stderr)
        return 2

    opener = build_opener(args.no_proxy)

    for idx, name in enumerate(datasets, 1):
        print(f"\n=== {idx}/{len(datasets)}: {name} ===")
        try:
            archive = download_one(
                opener,
                username,
                password,
                name,
                SMPLX_DATASETS[name],
                archive_dir,
            )
            if args.extract:
                extract_one(archive, extract_dir)
                print(f"[{name}] extraction complete")
                if args.delete_archives:
                    archive.unlink()
                    print(f"[{name}] archive deleted")
        except Exception as e:
            print(f"\nERROR: {e}", file=sys.stderr)
            print("Stopping immediately; already completed datasets are kept.", file=sys.stderr)
            return 1

    print("\nAll requested datasets completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
