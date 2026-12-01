"""Fetch every image referenced by the exported split JSON files.

Existing local images are hard-linked (or copied) into ``data/coco2014`` so the
54,227 requested files are all available under ``<filepath>/<filename>``.
Missing files are downloaded from the COCO image server with a small thread
pool and retries.  Resumable: existing files are skipped.

    python scripts/fetch_split_images.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
LOCAL = ROOT / "data" / "coco"
DEST = ROOT / "data" / "coco2014"
BASE_URL = "http://images.cocodataset.org"
WORKERS = 24
RETRIES = 5
TIMEOUT = 120


def requested_images() -> list[Path]:
    wanted: list[Path] = []
    seen: set[Path] = set()
    for name in ("train_1k_per_class", "val_1k", "test_5k"):
        payload = json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))
        for row in payload["images"]:
            rel = Path(row["filepath"]) / row["filename"]
            if rel not in seen:
                seen.add(rel)
                wanted.append(rel)
    return wanted


def local_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        directory = LOCAL / split / "images"
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.is_file():
                index.setdefault(path.name, path)
    return index


def place_existing(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".linktmp")
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
        temporary.replace(destination)
        return "linked"
    except OSError:
        temporary.unlink(missing_ok=True)
        shutil.copy2(source, destination)
        return "copied"


def download(rel: Path, destination: Path) -> str:
    url = f"{BASE_URL}/{rel.as_posix()}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "mmrcs-split-retrieval/1.0"})
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                with open(temporary, "wb") as handle:
                    shutil.copyfileobj(response, handle, 1 << 20)
            if temporary.stat().st_size == 0:
                raise OSError("empty response")
            temporary.replace(destination)
            return "downloaded"
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            if attempt < RETRIES:
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"failed to download {url}: {last_error}")


def verify(path: Path) -> tuple[bool, str]:
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.size
        return True, ""
    except Exception as exc:  # noqa: BLE001 - report the exact failure
        return False, str(exc)


def main() -> int:
    wanted = requested_images()
    index = local_index()
    print(f"requested unique images: {len(wanted):,}", flush=True)

    counts = {"present": 0, "linked": 0, "copied": 0, "downloaded": 0}
    to_download: list[tuple[Path, Path]] = []
    started = time.time()

    for number, rel in enumerate(wanted, start=1):
        destination = DEST / rel
        if destination.is_file() and destination.stat().st_size > 0:
            counts["present"] += 1
        elif rel.name in index:
            result = place_existing(index[rel.name], destination)
            counts[result] += 1
        else:
            to_download.append((rel, destination))
        if number % 5000 == 0:
            print(
                f"  scanned {number:,}/{len(wanted):,} | "
                f"present={counts['present']:,} linked={counts['linked']:,} "
                f"copied={counts['copied']:,} to_download={len(to_download):,}",
                flush=True,
            )

    print(
        f"local placement done: present={counts['present']:,} linked={counts['linked']:,} "
        f"copied={counts['copied']:,} to_download={len(to_download):,}",
        flush=True,
    )

    failures: list[tuple[str, str]] = []
    completed = 0
    if to_download:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {
                pool.submit(download, rel, destination): rel
                for rel, destination in to_download
            }
            for future in as_completed(futures):
                rel = futures[future]
                completed += 1
                try:
                    result = future.result()
                    counts[result] += 1
                except Exception as exc:  # noqa: BLE001
                    failures.append((rel.as_posix(), str(exc)))
                if completed % 500 == 0 or completed == len(to_download):
                    elapsed = time.time() - started
                    rate = completed / max(elapsed, 1e-9)
                    print(
                        f"  downloaded {completed:,}/{len(to_download):,} "
                        f"({rate:.1f}/s, {elapsed / 60:.1f} min) | failures={len(failures)}",
                        flush=True,
                    )

    print("checking every requested image with PIL ...", flush=True)
    bad: list[tuple[str, str]] = []
    for number, rel in enumerate(wanted, start=1):
        ok, error = verify(DEST / rel)
        if not ok:
            bad.append((rel.as_posix(), error))
        if number % 10000 == 0:
            print(f"  verified {number:,}/{len(wanted):,}", flush=True)

    print("\n=== summary ===")
    print(f"requested          : {len(wanted):,}")
    print(f"already present    : {counts['present']:,}")
    print(f"hard-linked        : {counts['linked']:,}")
    print(f"copied             : {counts['copied']:,}")
    print(f"downloaded         : {counts['downloaded']:,}")
    print(f"download failures  : {len(failures):,}")
    print(f"PIL verification   : {len(wanted) - len(bad):,} ok / {len(bad):,} bad")
    if failures:
        for item in failures[:20]:
            print("  FAILED", item)
    if bad:
        for item in bad[:20]:
            print("  BAD", item)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
