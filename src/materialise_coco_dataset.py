"""Materialise the 5,000-image COCO Karpathy test split once.

Run this before ``notebooks/00_zero_shot_retrieval.ipynb`` when the materialised
dataset does not exist yet:

    uv run python src/materialise_coco_dataset.py

The notebook calls this script through ``subprocess`` when needed, because
Windows notebooks cannot safely start a multiprocessing pool from a cell (the
child processes re-import the notebook).  After the first run, the notebook
only reads the saved dataset from disk.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from zero_shot_utils import (  # noqa: E402
    EXPECTED_TEST_IMAGES,
    materialise_coco_test,
    write_materialisation_meta,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "data" / "zero_shot" / "zero_shot_images_5k_test",
        help="destination for the materialised Hugging Face dataset",
    )
    parser.add_argument(
        "--local-image-dir",
        type=Path,
        default=ROOT / "data" / "coco" / "test" / "images",
        help="fallback directory for dead COCO URLs",
    )
    parser.add_argument("--num-proc", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset, status = materialise_coco_test(
        args.dataset_dir,
        expected_rows=EXPECTED_TEST_IMAGES,
        num_proc=args.num_proc,
        force=args.force,
        local_image_dir=args.local_image_dir,
    )
    meta = write_materialisation_meta(args.dataset_dir, dataset)
    print(f"status: {status}", flush=True)
    print(f"rows: {len(dataset):,}", flush=True)
    print(f"image sources: {json.dumps(meta['image_source_counts'], sort_keys=True)}", flush=True)
    print(f"dataset: {args.dataset_dir}", flush=True)
    print(f"metadata: {Path(str(args.dataset_dir) + '.meta.json')}", flush=True)


if __name__ == "__main__":
    main()
