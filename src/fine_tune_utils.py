"""Fine-tuning utilities for COCO image--text retrieval with EmbeddingGemma 2.

Design
------
The 740M-parameter EmbeddingGemma 2 backbone is kept frozen.  Three small
residual adapters (image, document, query) are trained on cached backbone
embeddings with a symmetric contrastive objective.  This is the largest
model update that fits comfortably on an 8 GB laptop GPU while still using
the full COCO train split.

Everything that can change an embedding is part of a cache fingerprint, so a
cache hit is only possible when the model, split, prompt, inputs, dtype and
device all match.

The module deliberately contains no notebook state.  ``notebooks/01`` is a
thin orchestration layer over these functions.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import zero_shot_utils as zs

CAPTIONS_PER_IMAGE = zs.CAPTIONS_PER_IMAGE
DATASET_NAME = "coco-karpathy"
CACHE_VERSION = 1
DEFAULT_EMBEDDING_DIM = 768


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def normalise_caption(text: Any) -> str:
    """Collapse whitespace so local JSON and the HF split agree exactly."""
    return " ".join(str(text).split())


def load_coco_split(
    coco_root: str | Path,
    split: str,
    *,
    captions_per_image: int = CAPTIONS_PER_IMAGE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one local COCO split in ``captions.json`` row order.

    Local JSON files occasionally carry six or seven captions for an image
    (the Karpathy release keeps the extra annotations).  The retrieval
    protocol is the standard five-caption one, so the first five are kept and
    the truncation is reported in the audit dictionary.
    """
    split_dir = Path(coco_root) / split
    captions_path = split_dir / "captions.json"
    if not captions_path.is_file():
        raise FileNotFoundError(f"missing caption table: {captions_path}")

    raw_rows = json.loads(captions_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    truncated_rows = 0
    missing_images: list[str] = []

    for row_index, raw in enumerate(raw_rows):
        captions = [
            normalise_caption(caption)
            for caption in raw.get("captions", [])
            if str(caption).strip()
        ]
        if len(captions) < captions_per_image:
            raise ValueError(
                f"{split} row {row_index} ({raw.get('image')}) has {len(captions)} "
                f"captions, expected at least {captions_per_image}"
            )
        if len(captions) > captions_per_image:
            truncated_rows += 1
        captions = captions[:captions_per_image]

        filename = str(raw["image"])
        image_path = split_dir / "images" / filename
        if not image_path.is_file():
            missing_images.append(filename)

        rows.append(
            {
                "image": filename,
                "cocoid": int(raw["cocoid"]),
                "captions": captions,
                "source_row": row_index,
            }
        )

    if missing_images:
        raise FileNotFoundError(
            f"{split} is missing {len(missing_images)} images, e.g. {missing_images[:3]}"
        )

    audit = {
        "split": split,
        "images": len(rows),
        "captions": len(rows) * captions_per_image,
        "captions_per_image": captions_per_image,
        "rows_with_extra_captions_truncated": truncated_rows,
        "order": "captions.json row order",
        "caption_normalisation": "whitespace collapsed; first five captions kept",
    }
    return rows, audit


def load_split_file(
    split_file: str | Path,
    *,
    image_root: str | Path,
    split_name: str | None = None,
    captions_per_image: int = CAPTIONS_PER_IMAGE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load an exported split JSON (``data/splits/*.json``) in file order.

    The exported split mixes ``train2014`` and ``val2014`` files under one
    root, so each row carries an ``image_path`` of the form
    ``<filepath>/<filename>`` alongside the plain filename.  The row structure
    is otherwise identical to :func:`load_coco_split`.
    """
    split_file = Path(split_file)
    payload = json.loads(split_file.read_text(encoding="utf-8"))
    image_root = Path(image_root)
    raw_rows = payload.get("images", [])
    declared = int(payload.get("num_images", len(raw_rows)))
    if declared != len(raw_rows):
        raise ValueError(
            f"{split_file.name}: declares {declared} images but contains {len(raw_rows)} rows"
        )

    rows: list[dict[str, Any]] = []
    truncated_rows = 0
    missing_images: list[str] = []

    for row_index, raw in enumerate(raw_rows):
        captions = [
            normalise_caption(caption)
            for caption in raw.get("captions", [])
            if str(caption).strip()
        ]
        if len(captions) < captions_per_image:
            raise ValueError(
                f"{split_file.name} row {row_index} ({raw.get('filename')}) has "
                f"{len(captions)} captions, expected at least {captions_per_image}"
            )
        if len(captions) > captions_per_image:
            truncated_rows += 1
        captions = captions[:captions_per_image]

        filename = str(raw["filename"])
        filepath = str(raw.get("filepath", "")).strip()
        relative = Path(filepath) / filename if filepath else Path(filename)
        if not (image_root / relative).is_file():
            missing_images.append(relative.as_posix())

        rows.append(
            {
                "image": filename,
                "cocoid": int(raw["cocoid"]),
                "captions": captions,
                "source_row": row_index,
                "image_path": relative.as_posix(),
            }
        )

    if missing_images:
        raise FileNotFoundError(
            f"{split_file.name} is missing {len(missing_images)} images under "
            f"{image_root}, e.g. {missing_images[:3]}"
        )

    digest = hashlib.sha256(
        ",".join(str(row["cocoid"]) for row in rows).encode()
    ).hexdigest()
    expected_digest = payload.get("cocoid_sha256")
    if expected_digest and digest != expected_digest:
        raise ValueError(
            f"{split_file.name}: cocoid digest {digest} does not match the file's "
            f"declared {expected_digest}"
        )

    split = split_name or split_file.stem
    audit = {
        "split": split,
        "images": len(rows),
        "captions": len(rows) * captions_per_image,
        "captions_per_image": captions_per_image,
        "rows_with_extra_captions_truncated": truncated_rows,
        "order": f"{split_file.name} file order",
        "caption_normalisation": "whitespace collapsed; first five captions kept",
        "split_file": split_file.as_posix(),
        "cocoid_sha256": digest,
    }
    return rows, audit


def build_caption_table(
    rows: Sequence[dict[str, Any]],
    *,
    captions_per_image: int = CAPTIONS_PER_IMAGE,
) -> tuple[list[dict[str, Any]], list[str], np.ndarray, np.ndarray]:
    """Build the row-major caption pool used by every retrieval direction."""
    images: list[dict[str, Any]] = []
    captions: list[str] = []
    owners: list[int] = []
    sentence_indices: list[int] = []

    for image_idx, row in enumerate(rows):
        sentences = list(row["captions"])
        if len(sentences) != captions_per_image:
            raise ValueError(
                f"image {image_idx} has {len(sentences)} captions, "
                f"expected {captions_per_image}"
            )
        images.append(
            {
                "image_idx": image_idx,
                "cocoid": int(row["cocoid"]),
                "filename": str(row["image"]),
                "num_captions": len(sentences),
            }
        )
        for sentence_idx, sentence in enumerate(sentences):
            captions.append(sentence)
            owners.append(image_idx)
            sentence_indices.append(sentence_idx)

    return (
        images,
        captions,
        np.asarray(owners, dtype=np.int32),
        np.asarray(sentence_indices, dtype=np.int16),
    )


class LocalCocoImages(Sequence):
    """Lazily decode local JPEGs so a 30k-image encode stays RAM-light."""

    def __init__(self, image_dir: str | Path, rows: Sequence[dict[str, Any]]):
        self.image_dir = Path(image_dir)
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int | slice) -> Any:
        if isinstance(item, slice):
            return [self[index] for index in range(*item.indices(len(self)))]
        from PIL import Image

        row = self.rows[int(item)]
        with Image.open(self.image_dir / row.get("image_path", row["image"])) as handle:
            image = handle.convert("RGB")
            image.load()
        return {"image": image}


class LocalCocoDataset:
    """Dataset adapter for the zero-shot plotting helpers (``url`` field)."""

    def __init__(self, image_dir: str | Path, rows: Sequence[dict[str, Any]]):
        self.image_dir = Path(image_dir)
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from PIL import Image

        row = self.rows[int(index)]
        with Image.open(self.image_dir / row.get("image_path", row["image"])) as handle:
            image = handle.convert("RGB")
            image.load()
        return {
            "url": image,
            "sentences": list(row["captions"]),
            "cocoid": int(row["cocoid"]),
            "filename": str(row["image"]),
            "image_idx": int(index),
        }


def image_input_sha256(image_dir: str | Path, rows: Sequence[dict[str, Any]]) -> str:
    """Fingerprint the exact file names and sizes in row order."""
    image_dir = Path(image_dir)
    entries = []
    for row in rows:
        relative = row.get("image_path", row["image"])
        path = image_dir / relative
        entries.append(f"{relative}|{path.stat().st_size}")
    return zs.sha256_values(entries)


# ---------------------------------------------------------------------------
# Cache-keyed backbone embeddings
# ---------------------------------------------------------------------------
def build_embedding_meta(
    model: Any,
    *,
    split: str,
    kind: str,
    prompt_name: str | None,
    count: int,
    input_sha256: str,
    order: str,
    dtype: str,
    device: str,
    preprocessing: str,
) -> dict[str, Any]:
    payload = zs.embedding_cache_payload(
        model,
        kind=kind,
        prompt_name=prompt_name,
        count=int(count),
        input_sha256=input_sha256,
        order=order,
        dtype=dtype,
        device=device,
    )
    payload.update(
        {
            "cache_version": CACHE_VERSION,
            "dataset": DATASET_NAME,
            "split": split,
            "preprocessing": preprocessing,
        }
    )
    return zs.make_cache_meta(payload)


def active_precompute_pid(cache_root: str | Path) -> int | None:
    """Return the PID of a live embedding-precompute job, clearing stale locks.

    The notebook and the CLI share one embedding cache.  Running both at the
    same time loads two copies of the 740M backbone and exhausts host memory,
    so the CLI writes its PID to ``.precompute.lock`` and removes it on exit.
    A lock whose process is gone is deleted here so a crashed job never blocks
    the notebook forever.
    """
    lock_path = Path(cache_root) / ".precompute.lock"
    if not lock_path.is_file():
        return None
    try:
        pid = int(lock_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        lock_path.unlink(missing_ok=True)
        return None

    if os.name == "nt":
        import ctypes

        # Never use os.kill(pid, 0) on Windows: it terminates the process.
        process = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        alive = bool(process)
        if process:
            ctypes.windll.kernel32.CloseHandle(process)
    else:
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False

    if not alive:
        lock_path.unlink(missing_ok=True)
        return None
    return pid


def load_or_build_embeddings(
    model: Any,
    inputs: Any,
    *,
    cache_dir: str | Path,
    stem: str,
    split: str,
    kind: str,
    prompt_name: str | None,
    count: int,
    input_sha256: str,
    order: str,
    preprocessing: str,
    batch_size: int,
    chunk_size: int,
    device: str,
    dtype: str,
    force: bool = False,
) -> tuple[np.ndarray, dict[str, Any], str, float]:
    """Load a whole embedding matrix or encode it in resumable chunks."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = build_embedding_meta(
        model,
        split=split,
        kind=kind,
        prompt_name=prompt_name,
        count=count,
        input_sha256=input_sha256,
        order=order,
        dtype=dtype,
        device=device,
        preprocessing=preprocessing,
    )
    array_path = cache_dir / f"{stem}.npy"
    meta_path = cache_dir / f"{stem}.json"

    array = None if force else zs.load_cached_embeddings(array_path, meta_path, meta)
    if array is None:
        started = time.time()
        chunk_dir = cache_dir / f"chunks_{stem}"
        array = zs.embed_in_chunks(
            model,
            inputs,
            chunk_dir,
            meta=meta,
            kind=kind,
            prompt_name=prompt_name,
            chunk_size=int(chunk_size),
            batch_size=int(batch_size),
            force=force,
        )
        zs.save_embeddings(array, array_path, meta_path, meta)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        status = "computed"
        elapsed = time.time() - started
    else:
        status = "loaded"
        elapsed = 0.0

    payload = meta["payload"]
    expected = (int(payload["count"]), int(payload["model"]["embedding_dim"]))
    if tuple(array.shape) != expected or array.dtype != np.float32:
        raise RuntimeError(
            f"{stem}: cache has {array.shape}/{array.dtype}, expected {expected}/float32"
        )
    return np.ascontiguousarray(array), meta, status, elapsed


def _prepare_rows(
    model: Any,
    rows: list[dict[str, Any]],
    audit: dict[str, Any],
    image_dir: str | Path,
    cache_dir: str | Path,
    *,
    split: str,
    image_order: str,
    image_batch_size: int = 48,
    text_batch_size: int = 256,
    image_chunk_size: int = 512,
    text_chunk_size: int = 2048,
    device: str = "cuda",
    dtype: str = "bfloat16",
    force: bool = False,
) -> dict[str, Any]:
    """Shared cache preparation for local-directory and exported splits."""
    image_dir = Path(image_dir)
    cache_dir = Path(cache_dir)
    images, captions, owners, sentence_indices = build_caption_table(rows)

    image_embeddings, image_meta, image_status, image_seconds = load_or_build_embeddings(
        model,
        LocalCocoImages(image_dir, rows),
        cache_dir=cache_dir,
        stem="image_embeddings",
        split=split,
        kind="image",
        prompt_name=None,
        count=len(rows),
        input_sha256=image_input_sha256(image_dir, rows),
        order=image_order,
        preprocessing="RGB; EmbeddingGemma 2 image processor defaults",
        batch_size=image_batch_size,
        chunk_size=image_chunk_size,
        device=device,
        dtype=dtype,
        force=force,
    )

    caption_sha = zs.sha256_values(captions)
    caption_order = (
        f"first {CAPTIONS_PER_IMAGE} captions per image, row-major "
        "(image 0 captions 1-5, image 1 captions 1-5, ...)"
    )
    caption_preprocessing = "whitespace collapsed; first five captions per image"

    document_embeddings, document_meta, document_status, document_seconds = (
        load_or_build_embeddings(
            model,
            captions,
            cache_dir=cache_dir,
            stem="caption_document_embeddings",
            split=split,
            kind="text",
            prompt_name=zs.DOCUMENT_PROMPT_NAME,
            count=len(captions),
            input_sha256=caption_sha,
            order=caption_order,
            preprocessing=caption_preprocessing,
            batch_size=text_batch_size,
            chunk_size=text_chunk_size,
            device=device,
            dtype=dtype,
            force=force,
        )
    )
    query_embeddings, query_meta, query_status, query_seconds = load_or_build_embeddings(
        model,
        captions,
        cache_dir=cache_dir,
        stem="caption_query_embeddings",
        split=split,
        kind="text",
        prompt_name=zs.QUERY_PROMPT_NAME,
        count=len(captions),
        input_sha256=caption_sha,
        order=caption_order,
        preprocessing=caption_preprocessing,
        batch_size=text_batch_size,
        chunk_size=text_chunk_size,
        device=device,
        dtype=dtype,
        force=force,
    )

    return {
        "split": split,
        "rows": rows,
        "audit": audit,
        "images": images,
        "captions": captions,
        "owners": owners,
        "sentence_indices": sentence_indices,
        "num_images": len(rows),
        "num_captions": len(captions),
        "image_embeddings": image_embeddings,
        "document_embeddings": document_embeddings,
        "query_embeddings": query_embeddings,
        "image_meta": image_meta,
        "document_meta": document_meta,
        "query_meta": query_meta,
        "cache_status": {
            "image": image_status,
            "document": document_status,
            "query": query_status,
        },
        "cache_seconds": {
            "image": image_seconds,
            "document": document_seconds,
            "query": query_seconds,
        },
        "cache_dir": cache_dir,
    }


def prepare_split(
    model: Any,
    coco_root: str | Path,
    split: str,
    cache_root: str | Path,
    *,
    image_batch_size: int = 48,
    text_batch_size: int = 256,
    image_chunk_size: int = 512,
    text_chunk_size: int = 2048,
    device: str = "cuda",
    dtype: str = "bfloat16",
    force: bool = False,
) -> dict[str, Any]:
    """Load one local split and make sure all three embedding matrices are cached."""
    rows, audit = load_coco_split(coco_root, split)
    image_dir = Path(coco_root) / split / "images"
    cache_dir = Path(cache_root) / split
    return _prepare_rows(
        model,
        rows,
        audit,
        image_dir,
        cache_dir,
        split=split,
        image_order=f"row order of data/coco/{split}/captions.json",
        image_batch_size=image_batch_size,
        text_batch_size=text_batch_size,
        image_chunk_size=image_chunk_size,
        text_chunk_size=text_chunk_size,
        device=device,
        dtype=dtype,
        force=force,
    )


def prepare_split_from_file(
    model: Any,
    split_file: str | Path,
    image_root: str | Path,
    cache_root: str | Path,
    *,
    split: str,
    image_batch_size: int = 48,
    text_batch_size: int = 256,
    image_chunk_size: int = 512,
    text_chunk_size: int = 2048,
    device: str = "cuda",
    dtype: str = "bfloat16",
    force: bool = False,
) -> dict[str, Any]:
    """Cache one exported split (``data/splits/*.json``) under ``cache_root/split``."""
    rows, audit = load_split_file(split_file, image_root=image_root, split_name=split)
    return _prepare_rows(
        model,
        rows,
        audit,
        Path(image_root),
        Path(cache_root) / split,
        split=split,
        image_order=f"row order of {Path(split_file).name}",
        image_batch_size=image_batch_size,
        text_batch_size=text_batch_size,
        image_chunk_size=image_chunk_size,
        text_chunk_size=text_chunk_size,
        device=device,
        dtype=dtype,
        force=force,
    )


def bundle_fingerprint(bundle: dict[str, Any]) -> str:
    return zs.fingerprint(
        {
            "split": bundle["split"],
            "image": bundle["image_meta"]["fingerprint"],
            "document": bundle["document_meta"]["fingerprint"],
            "query": bundle["query_meta"]["fingerprint"],
        }
    )


# ---------------------------------------------------------------------------
# Hard negatives
# ---------------------------------------------------------------------------
def mine_hard_negatives(
    image_embeddings: np.ndarray,
    *,
    k: int = 32,
    exclude_self: bool = True,
    chunk_size: int = 1024,
    device: str | None = None,
) -> np.ndarray:
    """Cosine top-k image neighbours, computed in bounded GPU chunks."""
    matrix = np.ascontiguousarray(image_embeddings, dtype=np.float32)
    count = len(matrix)
    k = int(min(k, count - (1 if exclude_self else 0)))
    if k < 1:
        raise ValueError("not enough images to mine hard negatives")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    gallery = torch.as_tensor(matrix, dtype=torch.float32, device=device)
    output = np.empty((count, k), dtype=np.int32)

    for start in range(0, count, chunk_size):
        end = min(count, start + chunk_size)
        similarity = gallery[start:end] @ gallery.T
        if exclude_self:
            rows = torch.arange(start, end, device=device)
            similarity[torch.arange(end - start, device=device), rows] = -torch.inf
        _, indices = torch.topk(similarity, k, dim=1, largest=True, sorted=True)
        output[start:end] = indices.cpu().numpy().astype(np.int32)

    return output


def load_or_mine_hard_negatives(
    image_embeddings: np.ndarray,
    image_meta: dict[str, Any],
    cache_path: str | Path,
    *,
    k: int = 32,
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, Any], str]:
    cache_path = Path(cache_path)
    meta_path = cache_path.with_suffix(".json")
    meta = {
        "cache_version": CACHE_VERSION,
        "kind": "hard_negatives",
        "k": int(k),
        "image_fingerprint": image_meta["fingerprint"],
        "count": int(len(image_embeddings)),
        "order": "row order of the train split; self excluded",
        "metric": "cosine on frozen image embeddings",
    }
    if meta_path.is_file() and cache_path.is_file():
        stored = zs.read_json(meta_path)
        if stored == meta:
            array = np.load(cache_path)
            if array.shape == (len(image_embeddings), k) and array.dtype == np.int32:
                print(f"  hard-negative cache hit: {cache_path.name} {array.shape}", flush=True)
                return array, meta, "loaded"
        print("  hard-negative cache invalid; mining again", flush=True)

    started = time.time()
    array = mine_hard_negatives(image_embeddings, k=k, device=device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp.npy")
    np.save(temporary, array)
    temporary.replace(cache_path)
    zs.save_json(meta, meta_path)
    print(f"  hard negatives mined in {time.time() - started:.1f}s: {array.shape}", flush=True)
    return array, meta, "computed"


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------
@dataclass
class AdapterConfig:
    hidden_dim: int = 1024
    dropout: float = 0.10
    input_dropout: float = 0.10
    scale_init: float = 1.0


class ResidualAdapter(nn.Module):
    """LayerNorm -> MLP -> residual, then L2 normalise.

    The second linear layer is zero-initialised, so a freshly created adapter
    is exactly the identity (up to the final re-normalisation).  Training
    therefore starts at the zero-shot solution.
    """

    def __init__(
        self,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        hidden_dim: int = 1024,
        dropout: float = 0.10,
        input_dropout: float = 0.10,
        scale_init: float = 1.0,
    ):
        super().__init__()
        self.input_dropout = float(input_dropout)
        self.norm = nn.LayerNorm(embedding_dim)
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(hidden_dim, embedding_dim)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.input_dropout > 0.0:
            x = F.dropout(x, p=self.input_dropout)
        hidden = self.fc1(self.norm(x))
        hidden = self.act(hidden)
        hidden = self.dropout(hidden)
        residual = self.fc2(hidden)
        return F.normalize(x + self.scale * residual, dim=-1)


class RetrievalAdapterModel(nn.Module):
    """Three modality adapters plus a learnable inverse temperature."""

    def __init__(
        self,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        config: AdapterConfig | None = None,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.config = config or AdapterConfig()
        kwargs = dict(
            embedding_dim=self.embedding_dim,
            hidden_dim=self.config.hidden_dim,
            dropout=self.config.dropout,
            input_dropout=self.config.input_dropout,
            scale_init=self.config.scale_init,
        )
        self.image_adapter = ResidualAdapter(**kwargs)
        self.document_adapter = ResidualAdapter(**kwargs)
        self.query_adapter = ResidualAdapter(**kwargs)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.image_adapter(x)

    def encode_document(self, x: torch.Tensor) -> torch.Tensor:
        return self.document_adapter(x)

    def encode_query(self, x: torch.Tensor) -> torch.Tensor:
        return self.query_adapter(x)

    def temperature_scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(0.0, math.log(100.0)).exp()

    def parameter_counts(self) -> dict[str, int]:
        return {
            "image_adapter": sum(p.numel() for p in self.image_adapter.parameters()),
            "document_adapter": sum(p.numel() for p in self.document_adapter.parameters()),
            "query_adapter": sum(p.numel() for p in self.query_adapter.parameters()),
            "logit_scale": 1,
            "trainable_total": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


def info_nce_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    hard_negatives: torch.Tensor | None,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-batch negatives plus optional per-row hard negatives.

    ``hard_negatives`` has shape ``(batch, num_hard, dim)`` and is appended to
    the in-batch gallery.  The positive for row ``i`` is column ``i``.
    """
    logits = anchor @ positive.T
    if hard_negatives is not None and hard_negatives.shape[1] > 0:
        hard_logits = torch.einsum("bd,bkd->bk", anchor, hard_negatives)
        logits = torch.cat([logits, hard_logits], dim=1)
    logits = logits * scale
    labels = torch.arange(anchor.shape[0], device=anchor.device)
    loss = F.cross_entropy(logits, labels)
    with torch.no_grad():
        accuracy = (logits.argmax(dim=1) == labels).float().mean()
    return loss, accuracy


# ---------------------------------------------------------------------------
# GPU retrieval helpers
# ---------------------------------------------------------------------------
def _as_float_tensor(value: Any, device: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device=device)


def topk_torch(
    query: Any,
    gallery: Any,
    k: int,
    *,
    exclude_self: bool = False,
    chunk_size: int = 1024,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k on GPU, returned as numpy int32/float32 arrays."""
    query_tensor = _as_float_tensor(query, device)
    gallery_tensor = _as_float_tensor(gallery, device)
    if query_tensor.ndim != 2 or gallery_tensor.ndim != 2:
        raise ValueError("query and gallery must be matrices")
    if query_tensor.shape[1] != gallery_tensor.shape[1]:
        raise ValueError("query and gallery dimensions differ")
    if exclude_self and len(query_tensor) != len(gallery_tensor):
        raise ValueError("self-exclusion requires aligned matrices")

    available = len(gallery_tensor) - (1 if exclude_self else 0)
    kk = int(min(k, available))
    if kk < 1:
        raise ValueError("k must be at least 1 after self-exclusion")

    indices = np.empty((len(query_tensor), kk), dtype=np.int32)
    scores = np.empty((len(query_tensor), kk), dtype=np.float32)
    for start in range(0, len(query_tensor), chunk_size):
        end = min(len(query_tensor), start + chunk_size)
        similarity = query_tensor[start:end] @ gallery_tensor.T
        if exclude_self:
            rows = torch.arange(start, end, device=device)
            similarity[torch.arange(end - start, device=device), rows] = -torch.inf
        values, columns = torch.topk(similarity, kk, dim=1, largest=True, sorted=True)
        indices[start:end] = columns.cpu().numpy().astype(np.int32)
        scores[start:end] = values.cpu().numpy().astype(np.float32)
    return indices, scores


@torch.inference_mode()
def adapt_arrays(
    model: RetrievalAdapterModel,
    image_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    *,
    device: str = "cuda",
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()

    def run(matrix: np.ndarray, function: Any) -> np.ndarray:
        parts = []
        for start in range(0, len(matrix), batch_size):
            batch = torch.as_tensor(
                np.ascontiguousarray(matrix[start : start + batch_size]),
                dtype=torch.float32,
                device=device,
            )
            parts.append(function(batch).cpu())
        return torch.cat(parts).numpy().astype(np.float32, copy=False)

    return (
        run(image_embeddings, model.encode_image),
        run(document_embeddings, model.encode_document),
        run(query_embeddings, model.encode_query),
    )


def retrieval_report(
    image_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    owners: np.ndarray,
    sentence_indices: np.ndarray,
    *,
    k: int = 10,
    ks: Sequence[int] = (1, 5, 10),
    device: str = "cuda",
    include_rankings: bool = True,
    include_image_to_image: bool = False,
    shuffle_seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate all four retrieval directions with the zero-shot protocol."""
    image_embeddings = np.ascontiguousarray(image_embeddings, dtype=np.float32)
    document_embeddings = np.ascontiguousarray(document_embeddings, dtype=np.float32)
    query_embeddings = np.ascontiguousarray(query_embeddings, dtype=np.float32)
    num_images = len(image_embeddings)

    image_to_text = topk_torch(
        image_embeddings, document_embeddings, k, device=device
    )
    text_to_image = topk_torch(query_embeddings, image_embeddings, k, device=device)
    text_to_text = topk_torch(
        query_embeddings,
        document_embeddings,
        k,
        exclude_self=True,
        device=device,
    )

    i2t_positives, t2i_positives, t2t_positives = zs.caption_positive_sets(
        owners, sentence_indices, num_images
    )
    metrics = {
        "Image → Text": zs.ranking_metrics(image_to_text[0], i2t_positives, ks=ks),
        "Text → Image": zs.ranking_metrics(text_to_image[0], t2i_positives, ks=ks),
        "Text → Text": zs.ranking_metrics(text_to_text[0], t2t_positives, ks=ks),
    }

    rng = np.random.default_rng(shuffle_seed)
    paired = float(np.mean(np.sum(image_embeddings[owners] * document_embeddings, axis=1)))
    shuffled = rng.permutation(len(document_embeddings))
    shuffled_score = float(
        np.mean(np.sum(image_embeddings[owners] * document_embeddings[shuffled], axis=1))
    )
    metrics["alignment"] = {
        "paired_image_caption_cosine": paired,
        "shuffled_image_caption_cosine": shuffled_score,
        "query_document_cosine": float(
            np.mean(np.sum(query_embeddings * document_embeddings, axis=1))
        ),
    }

    rankings: dict[str, Any] = {}
    if include_rankings:
        rankings["image_to_text"] = {
            "indices": image_to_text[0],
            "scores": image_to_text[1],
        }
        rankings["text_to_image"] = {
            "indices": text_to_image[0],
            "scores": text_to_image[1],
        }
        rankings["text_to_text"] = {
            "indices": text_to_text[0],
            "scores": text_to_text[1],
        }
    if include_image_to_image:
        i2i_indices, i2i_scores = topk_torch(
            image_embeddings,
            image_embeddings,
            k,
            exclude_self=True,
            device=device,
        )
        metrics["Image → Image"] = {
            "num_queries": int(num_images),
            "mean_top1_cosine": float(i2i_scores[:, 0].mean()),
            "mean_top5_cosine": float(i2i_scores[:, : min(5, i2i_scores.shape[1])].mean()),
            "note": "No ground-truth neighbour labels; never reported as Recall.",
        }
        if include_rankings:
            rankings["image_to_image"] = {
                "indices": i2i_indices,
                "scores": i2i_scores,
            }

    return {
        "metrics": metrics,
        "rankings": rankings,
        "num_images": int(num_images),
        "num_captions": int(len(document_embeddings)),
    }


def evaluate_bundle(
    model: RetrievalAdapterModel,
    bundle: dict[str, Any],
    *,
    device: str = "cuda",
    k: int = 10,
    include_rankings: bool = False,
    include_image_to_image: bool = False,
) -> dict[str, Any]:
    adapted = adapt_arrays(
        model,
        bundle["image_embeddings"],
        bundle["document_embeddings"],
        bundle["query_embeddings"],
        device=device,
    )
    return retrieval_report(
        *adapted,
        bundle["owners"],
        bundle["sentence_indices"],
        k=k,
        device=device,
        include_rankings=include_rankings,
        include_image_to_image=include_image_to_image,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 512
    lr: float = 3e-5
    weight_decay: float = 0.01
    temperature_lr: float = 1e-5
    warmup_fraction: float = 0.10
    num_hard_negatives: int = 4
    aux_text_weight: float = 0.10
    grad_clip: float = 1.0
    seed: int = 2026
    eval_every: int = 1
    patience: int = 10
    hidden_dim: int = 1024
    dropout: float = 0.10
    input_dropout: float = 0.10


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_from_config(config: TrainConfig, embedding_dim: int) -> RetrievalAdapterModel:
    return RetrievalAdapterModel(
        embedding_dim=embedding_dim,
        config=AdapterConfig(
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            input_dropout=config.input_dropout,
        ),
    )


def train_adapters(
    train_bundle: dict[str, Any],
    val_bundle: dict[str, Any],
    hard_negatives: np.ndarray,
    config: TrainConfig,
    *,
    device: str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train the three adapters on cached embeddings, selecting on validation."""
    _seed_everything(config.seed)
    embedding_dim = int(train_bundle["image_embeddings"].shape[1])
    model = _model_from_config(config, embedding_dim).to(device)

    train_images = torch.as_tensor(
        np.ascontiguousarray(train_bundle["image_embeddings"]),
        dtype=torch.float32,
        device=device,
    )
    train_documents = torch.as_tensor(
        np.ascontiguousarray(train_bundle["document_embeddings"]),
        dtype=torch.float32,
        device=device,
    )
    train_queries = torch.as_tensor(
        np.ascontiguousarray(train_bundle["query_embeddings"]),
        dtype=torch.float32,
        device=device,
    )
    hard_negative_indices = torch.as_tensor(
        np.ascontiguousarray(hard_negatives), dtype=torch.long, device=device
    )

    num_images = len(train_images)
    num_hard = int(config.num_hard_negatives)
    if num_hard > hard_negative_indices.shape[1]:
        raise ValueError(
            f"num_hard_negatives={num_hard} exceeds mined pool "
            f"{hard_negative_indices.shape[1]}"
        )
    batch_size = int(config.batch_size)
    steps_per_epoch = math.ceil(num_images / batch_size)
    total_steps = max(1, steps_per_epoch * int(config.epochs))

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or "logit_scale" in name:
            continue
        if parameter.ndim >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
            {
                "params": [model.logit_scale],
                "weight_decay": 0.0,
                "lr": config.temperature_lr,
            },
        ],
        lr=config.lr,
    )

    warmup_steps = int(total_steps * config.warmup_fraction)

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    rng = np.random.default_rng(config.seed)

    # The zero-initialised residual branch makes the untrained model exactly the
    # frozen identity.  Score it as epoch 0 and require every trained epoch to
    # beat it, so validation selection can never return something worse than the
    # zero-shot baseline by construction.
    identity_evaluation = evaluate_bundle(model, val_bundle, device=device, k=10)
    identity_metrics = identity_evaluation["metrics"]
    identity_score = 0.5 * (
        identity_metrics["Image → Text"]["R@1"]
        + identity_metrics["Text → Image"]["R@1"]
    )
    history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "train_loss": None,
            "train_i2t_loss": None,
            "train_t2i_loss": None,
            "train_t2t_loss": None,
            "train_i2t_accuracy": None,
            "train_t2i_accuracy": None,
            "train_t2t_accuracy": None,
            "lr": None,
            "temperature": float(1.0 / model.temperature_scale().detach()),
            "seconds": 0.0,
            "val_i2t_R@1": identity_metrics["Image → Text"]["R@1"],
            "val_i2t_R@5": identity_metrics["Image → Text"]["R@5"],
            "val_i2t_R@10": identity_metrics["Image → Text"]["R@10"],
            "val_i2t_mAP@10": identity_metrics["Image → Text"]["mAP@K"],
            "val_t2i_R@1": identity_metrics["Text → Image"]["R@1"],
            "val_t2i_R@5": identity_metrics["Text → Image"]["R@5"],
            "val_t2i_R@10": identity_metrics["Text → Image"]["R@10"],
            "val_t2i_mAP@10": identity_metrics["Text → Image"]["mAP@K"],
            "val_t2t_R@1": identity_metrics["Text → Text"]["R@1"],
            "val_t2t_R@5": identity_metrics["Text → Text"]["R@5"],
            "val_t2t_R@10": identity_metrics["Text → Text"]["R@10"],
            "val_t2t_mAP@10": identity_metrics["Text → Text"]["mAP@K"],
            "val_score": identity_score,
        }
    ]
    best_score = identity_score
    best_epoch = 0
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    epochs_without_improvement = 0
    if verbose:
        print(
            f"  epoch 00 | frozen identity | "
            f"I2T R@1 {identity_metrics['Image → Text']['R@1']:.4f} | "
            f"T2I R@1 {identity_metrics['Text → Image']['R@1']:.4f} | "
            f"T2T R@1 {identity_metrics['Text → Text']['R@1']:.4f} | "
            f"score {identity_score:.4f}",
            flush=True,
        )

    for epoch in range(1, int(config.epochs) + 1):
        model.train()
        started = time.time()
        permutation = rng.permutation(num_images)
        totals = {"loss": 0.0, "i2t": 0.0, "t2i": 0.0, "t2t": 0.0}
        accuracies = {"i2t": 0.0, "t2i": 0.0, "t2t": 0.0}
        batches = 0

        for start in range(0, num_images, batch_size):
            image_indices = permutation[start : start + batch_size]
            current_batch = len(image_indices)
            caption_indices = image_indices * CAPTIONS_PER_IMAGE + rng.integers(
                0, CAPTIONS_PER_IMAGE, current_batch
            )

            if num_hard > 0:
                columns = np.argsort(
                    rng.random((current_batch, hard_negative_indices.shape[1])), axis=1
                )[:, :num_hard]
                hard_images_np = hard_negatives[image_indices[:, None], columns]
                hard_captions_np = (
                    hard_images_np * CAPTIONS_PER_IMAGE
                    + rng.integers(0, CAPTIONS_PER_IMAGE, hard_images_np.shape)
                )
                hard_images = torch.as_tensor(hard_images_np, dtype=torch.long, device=device)
                hard_captions = torch.as_tensor(
                    hard_captions_np, dtype=torch.long, device=device
                )
            else:
                hard_images = None
                hard_captions = None

            image_indices_t = torch.as_tensor(image_indices, dtype=torch.long, device=device)
            caption_indices_t = torch.as_tensor(
                caption_indices, dtype=torch.long, device=device
            )

            image_vectors = model.encode_image(train_images[image_indices_t])
            document_vectors = model.encode_document(train_documents[caption_indices_t])
            query_vectors = model.encode_query(train_queries[caption_indices_t])

            if hard_captions is not None and hard_images is not None:
                hard_documents = model.encode_document(train_documents[hard_captions])
                hard_image_vectors = model.encode_image(train_images[hard_images])
            else:
                hard_documents = None
                hard_image_vectors = None

            scale = model.temperature_scale()
            i2t_loss, i2t_accuracy = info_nce_loss(
                image_vectors, document_vectors, hard_documents, scale
            )
            t2i_loss, t2i_accuracy = info_nce_loss(
                query_vectors, image_vectors, hard_image_vectors, scale
            )
            loss = 0.5 * (i2t_loss + t2i_loss)
            if config.aux_text_weight > 0.0:
                t2t_loss, t2t_accuracy = info_nce_loss(
                    query_vectors, document_vectors, hard_documents, scale
                )
                loss = loss + config.aux_text_weight * t2t_loss
            else:
                t2t_loss = torch.zeros((), device=device)
                t2t_accuracy = torch.zeros((), device=device)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            totals["loss"] += float(loss.detach())
            totals["i2t"] += float(i2t_loss.detach())
            totals["t2i"] += float(t2i_loss.detach())
            totals["t2t"] += float(t2t_loss.detach())
            accuracies["i2t"] += float(i2t_accuracy)
            accuracies["t2i"] += float(t2i_accuracy)
            accuracies["t2t"] += float(t2t_accuracy)
            batches += 1

            if verbose and batches % 20 == 0:
                print(
                    f"    epoch {epoch:02d} step {batches:03d}/{steps_per_epoch} "
                    f"loss={float(loss.detach()):.4f}",
                    flush=True,
                )

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": totals["loss"] / max(1, batches),
            "train_i2t_loss": totals["i2t"] / max(1, batches),
            "train_t2i_loss": totals["t2i"] / max(1, batches),
            "train_t2t_loss": totals["t2t"] / max(1, batches),
            "train_i2t_accuracy": accuracies["i2t"] / max(1, batches),
            "train_t2i_accuracy": accuracies["t2i"] / max(1, batches),
            "train_t2t_accuracy": accuracies["t2t"] / max(1, batches),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "temperature": float(1.0 / model.temperature_scale().detach()),
            "seconds": float(time.time() - started),
        }

        if epoch % config.eval_every == 0 or epoch == int(config.epochs):
            evaluation = evaluate_bundle(model, val_bundle, device=device, k=10)
            validation_metrics = evaluation["metrics"]
            score = 0.5 * (
                validation_metrics["Image → Text"]["R@1"]
                + validation_metrics["Text → Image"]["R@1"]
            )
            row.update(
                {
                    "val_i2t_R@1": validation_metrics["Image → Text"]["R@1"],
                    "val_i2t_R@5": validation_metrics["Image → Text"]["R@5"],
                    "val_i2t_R@10": validation_metrics["Image → Text"]["R@10"],
                    "val_i2t_mAP@10": validation_metrics["Image → Text"]["mAP@K"],
                    "val_t2i_R@1": validation_metrics["Text → Image"]["R@1"],
                    "val_t2i_R@5": validation_metrics["Text → Image"]["R@5"],
                    "val_t2i_R@10": validation_metrics["Text → Image"]["R@10"],
                    "val_t2i_mAP@10": validation_metrics["Text → Image"]["mAP@K"],
                    "val_t2t_R@1": validation_metrics["Text → Text"]["R@1"],
                    "val_t2t_R@5": validation_metrics["Text → Text"]["R@5"],
                    "val_t2t_R@10": validation_metrics["Text → Text"]["R@10"],
                    "val_t2t_mAP@10": validation_metrics["Text → Text"]["mAP@K"],
                    "val_score": score,
                }
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
                marker = " *"
            else:
                epochs_without_improvement += 1
                marker = ""
            if verbose:
                print(
                    f"  epoch {epoch:02d} | loss {row['train_loss']:.4f} | "
                    f"I2T R@1 {row['val_i2t_R@1']:.4f} | "
                    f"T2I R@1 {row['val_t2i_R@1']:.4f} | "
                    f"T2T R@1 {row['val_t2t_R@1']:.4f} | "
                    f"score {score:.4f}{marker}",
                    flush=True,
                )
        else:
            if verbose:
                print(
                    f"  epoch {epoch:02d} | loss {row['train_loss']:.4f} "
                    f"({row['seconds']:.1f}s)",
                    flush=True,
                )

        history.append(row)
        if epochs_without_improvement >= config.patience:
            if verbose:
                print(f"  early stopping at epoch {epoch} (patience {config.patience})")
            break

    if best_state is None:
        raise RuntimeError("training never produced a validation score")

    model.load_state_dict(best_state)
    best_evaluation = evaluate_bundle(
        model,
        val_bundle,
        device=device,
        k=10,
        include_rankings=True,
        include_image_to_image=False,
    )
    best_score = 0.5 * (
        best_evaluation["metrics"]["Image → Text"]["R@1"]
        + best_evaluation["metrics"]["Text → Image"]["R@1"]
    )
    trained_scores = [
        (float(row["val_score"]), int(row["epoch"]))
        for row in history
        if row["epoch"] > 0 and "val_score" in row
    ]
    trained_best_score, trained_best_epoch = (
        max(trained_scores) if trained_scores else (identity_score, 0)
    )

    return {
        "model": model,
        "config": config,
        "history": history,
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "identity_score": float(identity_score),
        "trained_best_score": float(trained_best_score),
        "trained_best_epoch": int(trained_best_epoch),
        "best_state_dict": best_state,
        "best_val": best_evaluation,
        "parameter_counts": model.parameter_counts(),
        "embedding_dim": embedding_dim,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_checkpoint(
    path: str | Path,
    result: dict[str, Any],
    *,
    model_identity: dict[str, Any],
    data_fingerprint: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "embedding_dim": int(result["embedding_dim"]),
        "config": asdict(result["config"]),
        "state_dict": result["best_state_dict"],
        "history": result["history"],
        "best_epoch": int(result["best_epoch"]),
        "best_score": float(result["best_score"]),
        "best_val": result["best_val"]["metrics"],
        "parameter_counts": result["parameter_counts"],
        "model_identity": model_identity,
        "data_fingerprint": data_fingerprint,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "extra": extra or {},
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return payload


def load_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
) -> tuple[RetrievalAdapterModel, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = TrainConfig(**payload["config"])
    model = _model_from_config(config, int(payload["embedding_dim"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


# ---------------------------------------------------------------------------
# Evaluation extras
# ---------------------------------------------------------------------------
def bootstrap_delta(
    fine_topk: np.ndarray,
    zero_topk: np.ndarray,
    positives: Sequence[Sequence[int]],
    *,
    k: int = 1,
    num_bootstrap: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired bootstrap confidence interval for a Recall@k difference."""
    if len(fine_topk) != len(positives) or len(zero_topk) != len(positives):
        raise ValueError("one positive set is required per query")
    hits_fine = np.array(
        [np.isin(fine_topk[i, :k], positives[i]).any() for i in range(len(positives))],
        dtype=np.float32,
    )
    hits_zero = np.array(
        [np.isin(zero_topk[i, :k], positives[i]).any() for i in range(len(positives))],
        dtype=np.float32,
    )
    rng = np.random.default_rng(seed)
    count = len(hits_fine)
    deltas = np.empty(num_bootstrap, dtype=np.float32)
    for index in range(num_bootstrap):
        sample = rng.integers(0, count, count)
        deltas[index] = hits_fine[sample].mean() - hits_zero[sample].mean()
    return {
        "delta": float(hits_fine.mean() - hits_zero.mean()),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "probability_improved": float((deltas > 0).mean()),
        "queries": int(count),
        "k": int(k),
    }


def pick_query_indices(values: Sequence[float], targets: Sequence[float]) -> list[int]:
    """Pick distinct rows whose values are closest to each requested target."""
    values = np.asarray(values, dtype=np.float64)
    chosen: list[int] = []
    for target in targets:
        for index in np.argsort(np.abs(values - float(target))):
            if int(index) not in chosen:
                chosen.append(int(index))
                break
    return chosen


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_training_curves(
    history: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    best_epoch: int | None = None,
) -> Any:
    plt = zs._load_pyplot()
    epochs = [row["epoch"] for row in history]
    loss_history = [row for row in history if row.get("train_loss") is not None]
    loss_epochs = [row["epoch"] for row in loss_history]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))

    axes[0].plot(loss_epochs, [row["train_loss"] for row in loss_history], color="#1f77b4", lw=2, label="total")
    axes[0].plot(loss_epochs, [row["train_i2t_loss"] for row in loss_history], color="#2ca02c", lw=1.5, label="image → text")
    axes[0].plot(loss_epochs, [row["train_t2i_loss"] for row in loss_history], color="#d62728", lw=1.5, label="text → image")
    axes[0].plot(loss_epochs, [row["train_t2t_loss"] for row in loss_history], color="#9467bd", lw=1.2, ls="--", label="text → text (aux)")
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("InfoNCE")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(epochs, [row["val_i2t_R@1"] for row in history], color="#2ca02c", lw=2, label="Image → Text")
    axes[1].plot(epochs, [row["val_t2i_R@1"] for row in history], color="#d62728", lw=2, label="Text → Image")
    axes[1].plot(epochs, [row["val_t2t_R@1"] for row in history], color="#9467bd", lw=1.5, ls="--", label="Text → Text")
    axes[1].plot(epochs, [row["val_score"] for row in history], color="#1f77b4", lw=1.2, ls=":", label="selection score")
    if best_epoch is not None:
        best_row = next((row for row in history if row["epoch"] == best_epoch), None)
        if best_row is not None:
            axes[1].scatter([best_epoch], [best_row["val_score"]], color="#1f77b4", s=45, zorder=5)
            label = "selected: frozen identity" if best_epoch == 0 else f"best epoch {best_epoch}"
            axes[1].annotate(
                label,
                xy=(best_epoch, best_row["val_score"]),
                xytext=(6, -14),
                textcoords="offset points",
                fontsize=8,
                color="#1f77b4",
            )
    axes[1].set_title("Validation R@1")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("R@1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)

    fig.suptitle("Adapter fine-tuning · train and validation curves", fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_metric_comparison(
    zero_shot_metrics: dict[str, Any],
    fine_tuned_metrics: dict[str, Any],
    output_path: str | Path,
    *,
    directions: Sequence[str] = ("Image → Text", "Text → Image"),
    metrics: Sequence[str] = ("R@1", "R@5", "R@10"),
) -> Any:
    plt = zs._load_pyplot()
    fig, axes = plt.subplots(1, len(directions), figsize=(6.0 * len(directions), 4.2), squeeze=False)
    x = np.arange(len(metrics))
    width = 0.36
    for ax, direction in zip(axes[0], directions):
        zero_values = [zero_shot_metrics[direction][name] for name in metrics]
        fine_values = [fine_tuned_metrics[direction][name] for name in metrics]
        zero_bars = ax.bar(x - width / 2, zero_values, width, color="#9aa5b1", label="zero-shot")
        fine_bars = ax.bar(x + width / 2, fine_values, width, color="#1f77b4", label="fine-tuned")
        for bars in (zero_bars, fine_bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.012,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x, metrics)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("score")
        ax.set_title(direction)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Retrieval quality · zero-shot vs fine-tuned adapters", fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_alignment_histograms(
    zero_image: np.ndarray,
    zero_document: np.ndarray,
    fine_image: np.ndarray,
    fine_document: np.ndarray,
    owners: np.ndarray,
    output_path: str | Path,
    *,
    bins: int = 60,
    seed: int = 2026,
) -> Any:
    plt = zs._load_pyplot()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(zero_document))
    groups = {
        "zero-shot paired": np.sum(zero_image[owners] * zero_document, axis=1),
        "zero-shot shuffled": np.sum(zero_image[owners] * zero_document[shuffled], axis=1),
        "fine-tuned paired": np.sum(fine_image[owners] * fine_document, axis=1),
        "fine-tuned shuffled": np.sum(fine_image[owners] * fine_document[shuffled], axis=1),
    }
    colors = ["#9aa5b1", "#d0d4d9", "#1f77b4", "#9ecae1"]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for (label, values), color in zip(groups.items(), colors):
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2.0, color=color, label=f"{label} (mean {values.mean():.3f})")
    ax.set_xlabel("cosine similarity")
    ax.set_ylabel("density")
    ax.set_title("Image / caption similarity · paired vs shuffled", loc="left")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig
