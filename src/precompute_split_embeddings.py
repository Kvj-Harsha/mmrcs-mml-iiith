"""Build the frozen EmbeddingGemma 2 caches for the exported train/val split.

This mirrors ``precompute_fine_tune_embeddings.py`` but reads the exported
``data/splits/*.json`` files and stores the result in a separate cache root, so
the original ``results/fine_tune_retrieval/embeddings`` caches are untouched.
The test split is deliberately not re-encoded: it is the same 5,000 COCO ids,
and the notebook reuses the existing test cache.

    .venv\\Scripts\\python.exe src\\precompute_split_embeddings.py

The job is resumable: chunk files survive an interrupted run.
"""
from __future__ import annotations

import argparse
import atexit
import faulthandler
import gc
import os
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fine_tune_utils as ft  # noqa: E402
import zero_shot_utils as zs  # noqa: E402

SPLIT_FILES = {
    "train": "train_1k_per_class.json",
    "val": "val_1k.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=ROOT / "data" / "coco2014")
    parser.add_argument("--split-root", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=ROOT / "results" / "fine_tune_retrieval" / "embeddings_split",
    )
    parser.add_argument(
        "--splits",
        default="train,val",
        help="comma-separated subset of train,val (default: both)",
    )
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--image-chunk-size", type=int, default=128)
    parser.add_argument("--text-chunk-size", type=int, default=2048)
    parser.add_argument("--hard-negative-k", type=int, default=32)
    parser.add_argument("--memory-every", type=float, default=60.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16")
    return parser.parse_args()


def report_memory(label: str) -> None:
    bits = []
    try:
        import psutil

        process = psutil.Process()
        bits.append(f"RSS {process.memory_info().rss / 1e9:.2f} GB")
        bits.append(f"system free {psutil.virtual_memory().available / 1e9:.2f} GB")
    except Exception:
        pass
    if torch.cuda.is_available():
        bits.append(f"VRAM allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        bits.append(f"VRAM reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB")
    if bits:
        print(f"  memory [{label}] " + " | ".join(bits), flush=True)


def start_memory_watchdog(interval_seconds: float) -> None:
    if interval_seconds <= 0:
        return

    def loop() -> None:
        while True:
            time.sleep(interval_seconds)
            report_memory("watchdog")

    threading.Thread(target=loop, daemon=True).start()


def main() -> None:
    faulthandler.enable()
    args = parse_args()
    start_memory_watchdog(args.memory_every)
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    unknown = set(splits) - set(SPLIT_FILES)
    if unknown:
        raise SystemExit(f"unknown splits: {sorted(unknown)}")

    args.cache_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.cache_root / ".precompute.lock"
    lock_path.write_text(str(os.getpid()), encoding="utf-8")
    atexit.register(lock_path.unlink, missing_ok=True)

    from sentence_transformers import SentenceTransformer

    dtype = getattr(torch, args.dtype)
    model_kwargs = {"dtype": dtype}
    try:
        model = SentenceTransformer(
            zs.MODEL_ID,
            device=args.device,
            model_kwargs=model_kwargs,
            config_kwargs={"audio_config": None},
            local_files_only=True,
        )
        source = "local cache"
    except Exception as exc:  # pragma: no cover - depends on the machine cache
        print(f"cached model unavailable ({exc}); downloading from the Hub", flush=True)
        model = SentenceTransformer(
            zs.MODEL_ID,
            device=args.device,
            model_kwargs=model_kwargs,
            config_kwargs={"audio_config": None},
            local_files_only=False,
        )
        source = "downloaded"

    model.max_seq_length = 512
    model.eval()
    identity = zs.model_identity(model)
    print(
        f"model: {zs.MODEL_ID} ({source}) | dim={identity['embedding_dim']} "
        f"| device={args.device} | dtype={args.dtype}",
        flush=True,
    )

    summary: dict[str, object] = {
        "model": identity,
        "device": args.device,
        "dtype": args.dtype,
        "split_files": {},
        "splits": {},
    }
    for split in splits:
        split_file = args.split_root / SPLIT_FILES[split]
        started = time.time()
        print(f"\n=== {split} ({split_file.name}) ===", flush=True)
        bundle = ft.prepare_split_from_file(
            model,
            split_file,
            args.image_root,
            args.cache_root,
            split=split,
            image_batch_size=args.image_batch_size,
            text_batch_size=args.text_batch_size,
            image_chunk_size=args.image_chunk_size,
            text_chunk_size=args.text_chunk_size,
            device=args.device,
            dtype=args.dtype,
            force=args.force,
        )
        print(
            f"{split}: {bundle['num_images']:,} images, "
            f"{bundle['num_captions']:,} captions | "
            f"cache={bundle['cache_status']} | {time.time() - started:.1f}s",
            flush=True,
        )
        print(
            f"  image {bundle['image_embeddings'].shape} | "
            f"document {bundle['document_embeddings'].shape} | "
            f"query {bundle['query_embeddings'].shape}",
            flush=True,
        )
        report_memory(f"after {split}")

        if split == "train":
            hard_negatives, hard_meta, hard_status = ft.load_or_mine_hard_negatives(
                bundle["image_embeddings"],
                bundle["image_meta"],
                args.cache_root / "train" / "image_hard_negatives.npy",
                k=args.hard_negative_k,
                device=args.device,
            )
            summary["hard_negatives"] = {
                "status": hard_status,
                "meta": hard_meta,
                "shape": list(hard_negatives.shape),
            }
            del hard_negatives

        summary["split_files"][split] = str(split_file)
        summary["splits"][split] = {  # type: ignore[index]
            "audit": bundle["audit"],
            "cache_status": bundle["cache_status"],
            "cache_seconds": bundle["cache_seconds"],
            "fingerprint": ft.bundle_fingerprint(bundle),
            "image_meta": bundle["image_meta"],
            "document_meta": bundle["document_meta"],
            "query_meta": bundle["query_meta"],
        }
        for key in (
            "image_embeddings",
            "document_embeddings",
            "query_embeddings",
            "rows",
            "images",
            "captions",
            "owners",
            "sentence_indices",
        ):
            bundle.pop(key, None)
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    zs.save_json(summary, args.cache_root / "precompute_summary.json")
    print(f"\nsummary saved: {args.cache_root / 'precompute_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
