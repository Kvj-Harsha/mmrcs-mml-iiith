"""Helpers for ``notebooks/00_zero_shot_retrieval.ipynb``.

The notebook evaluates zero-shot retrieval on the 5,000-image Karpathy COCO
test split with EmbeddingGemma 2.  This module owns the parts that are easier
to test outside a notebook:

* materialising the Hugging Face dataset so image bytes live on disk,
* content-addressed embedding caches,
* exact top-k retrieval with optional self-exclusion,
* retrieval metrics and image-quality metrics,
* the qualitative panels.

Every cache payload records the model, the exact inputs and their order, the
text prompt, the truncation length, the dtype and the device.  A cache hit is
only possible when the whole payload is identical.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "google/embeddinggemma-2"
QUERY_PROMPT_NAME = "SearchQuery"
DOCUMENT_PROMPT_NAME = "Document"
EXPECTED_TEST_IMAGES = 5_000
CAPTIONS_PER_IMAGE = 5
CACHE_VERSION = 1

DATASET_REPO = "yerevann/coco-karpathy"
DATASET_SPLIT = "test"


# ---------------------------------------------------------------------------
# Dataset materialisation
# ---------------------------------------------------------------------------
def trim_caption_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Keep the first five captions per image (10 Karpathy rows carry six)."""
    return {
        "sentences": [
            list(sentences)[:CAPTIONS_PER_IMAGE] for sentences in batch["sentences"]
        ]
    }


def materialise_image_batch(
    batch: dict[str, list[Any]],
    local_image_dir: str | None = None,
) -> dict[str, list[Any]]:
    """Decode URL-backed images and return detached PIL copies.

    ``datasets`` keeps a URL string in the arrow table when an ``Image`` column
    is cast from URLs.  Passing the decoded PIL image back through ``map``
    stores the bytes, which is what makes ``save_to_disk`` self-contained.

    A few Karpathy URLs no longer exist on ``images.cocodataset.org``.  When a
    remote fetch fails, the matching file from the local COCO test split is
    used instead so the evaluation still covers all 5,000 images.  The
    ``image_source`` column records which path supplied each row.
    """
    from datasets import Image as HFImage
    from PIL import Image

    decoder = HFImage()
    images = []
    sources = []

    for value, filename in zip(batch["url"], batch["filename"]):
        if value is None:
            raise ValueError("the dataset contains a row whose image decoded to None")

        path = value.get("path") if isinstance(value, dict) else None
        source = "embedded_bytes" if isinstance(value, dict) and value.get("bytes") is not None else "unknown"
        image = None

        try:
            image = decoder.decode_example(value)
            if path and str(path).startswith(("http://", "https://")):
                source = "hf_url"
            elif path:
                source = "local_path"
        except Exception:
            if not local_image_dir:
                raise
            fallback = Path(local_image_dir) / str(filename)
            if not fallback.is_file():
                raise FileNotFoundError(
                    f"remote image failed and no local fallback exists: {fallback}"
                ) from None
            image = Image.open(fallback)
            source = "local_fallback"

        if image is None:
            raise ValueError(f"image {filename!r} could not be decoded")
        images.append(image.convert("RGB").copy())
        sources.append(source)

    return {"url": images, "image_source": sources}


def _url_column_is_embedded(dataset: Any) -> tuple[bool, int]:
    """Return whether every ``Image`` cell stores bytes rather than a URL."""
    if "url" not in dataset.column_names:
        return False, 0
    missing = 0
    for value in dataset.data.table["url"]:
        row = value.as_py()
        if row is None or row.get("bytes") is None:
            missing += 1
    return missing == 0, missing


def load_materialised_dataset(
    dataset_dir: str | Path,
    expected_rows: int = EXPECTED_TEST_IMAGES,
) -> tuple[Any | None, str]:
    """Load a previously materialised dataset and validate its contents."""
    from datasets import Image, load_from_disk

    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        return None, "directory does not exist"

    try:
        dataset = load_from_disk(str(dataset_dir))
    except Exception as exc:  # pragma: no cover - depend on broken cache state
        return None, f"could not be loaded: {exc}"

    if len(dataset) != expected_rows:
        return None, f"expected {expected_rows:,} rows, found {len(dataset):,}"
    if "url" not in dataset.column_names or not isinstance(dataset.features["url"], Image):
        return None, "the url column is not a datasets.Image feature"
    if "sentences" not in dataset.column_names:
        return None, "the sentences column is missing"

    embedded, missing = _url_column_is_embedded(dataset)
    if not embedded:
        return None, f"{missing:,} rows still point at remote URLs instead of image bytes"

    lengths = {len(row) for row in dataset["sentences"]}
    if lengths != {CAPTIONS_PER_IMAGE}:
        return None, f"expected {CAPTIONS_PER_IMAGE} captions per image, found {sorted(lengths)}"

    return dataset, "ok"


def materialise_coco_test(
    dataset_dir: str | Path,
    *,
    expected_rows: int = EXPECTED_TEST_IMAGES,
    num_proc: int = 16,
    force: bool = False,
    local_image_dir: str | Path | None = None,
) -> tuple[Any, str]:
    """Load the HF split, decode every image, and save it once to ``dataset_dir``.

    Returns ``(dataset, status)`` where status is ``loaded`` or ``built``.
    ``local_image_dir`` is only used when a remote COCO URL is dead.
    """
    from datasets import Image, load_dataset

    dataset_dir = Path(dataset_dir)
    if not force:
        dataset, reason = load_materialised_dataset(dataset_dir, expected_rows)
        if dataset is not None:
            return dataset, "loaded"
        if dataset_dir.exists():
            print(f"Cached dataset is not usable ({reason}); rebuilding it.", flush=True)

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATASET_REPO} [{DATASET_SPLIT}] from the Hugging Face Hub ...", flush=True)
    dataset = load_dataset(DATASET_REPO, split=DATASET_SPLIT)
    if len(dataset) != expected_rows:
        raise RuntimeError(f"expected {expected_rows:,} test rows, found {len(dataset):,}")

    # Ten rows in the Karpathy test split carry six captions.  The evaluation
    # uses the standard five-caption pool of 25,000 captions.
    dataset = dataset.map(
        trim_caption_batch,
        batched=True,
        batch_size=1000,
        desc=f"Keeping {CAPTIONS_PER_IMAGE} captions per image",
    )

    # Keep URLs/paths raw for the map call: a dead URL must be caught inside
    # the worker so it can fall back to the local COCO copy.
    dataset = dataset.cast_column("url", Image(decode=False))
    dataset = dataset.add_column("image_source", ["pending"] * len(dataset))
    output_features = dataset.features.copy()
    output_features["url"] = Image(decode=True)

    map_kwargs = {
        "function": materialise_image_batch,
        "batched": True,
        "batch_size": 32,
        "fn_kwargs": {
            "local_image_dir": str(local_image_dir) if local_image_dir else None,
        },
        "features": output_features,
        "desc": f"Decoding {expected_rows:,} COCO test images",
    }
    t0 = time.time()
    if num_proc and num_proc > 1:
        try:
            dataset = dataset.map(num_proc=int(num_proc), **map_kwargs)
        except Exception as exc:  # notebooks on Windows can refuse to spawn
            print(f"Parallel materialisation failed ({exc}); retrying with one process.", flush=True)
            dataset = dataset.map(num_proc=None, **map_kwargs)
    else:
        dataset = dataset.map(num_proc=None, **map_kwargs)
    print(f"Decoded images in {time.time() - t0:.1f}s", flush=True)

    dataset.save_to_disk(str(dataset_dir))
    dataset, reason = load_materialised_dataset(dataset_dir, expected_rows)
    if dataset is None:
        raise RuntimeError(f"saved dataset failed validation: {reason}")
    return dataset, "built"


def write_materialisation_meta(dataset_dir: str | Path, dataset: Any) -> dict[str, Any]:
    """Record what was materialised next to (not inside) the dataset folder."""
    dataset_dir = Path(dataset_dir)
    cocoids = [int(value) for value in dataset["cocoid"]]
    filenames = [str(value) for value in dataset["filename"]]
    source_counts: dict[str, int] = {}
    if "image_source" in dataset.column_names:
        for value in dataset["image_source"]:
            source_counts[str(value)] = source_counts.get(str(value), 0) + 1
    meta = {
        "source": DATASET_REPO,
        "split": DATASET_SPLIT,
        "num_images": len(dataset),
        "captions_per_image": CAPTIONS_PER_IMAGE,
        "num_captions": len(dataset) * CAPTIONS_PER_IMAGE,
        "image_feature": str(dataset.features["url"]),
        "images_embedded_as_bytes": _url_column_is_embedded(dataset)[0],
        "image_source_counts": source_counts,
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "cocoid_sha256": sha256_values(cocoids),
        "filename_sha256": sha256_values(filenames),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = dataset_dir.parent / f"{dataset_dir.name}.meta.json"
    save_json(meta, path)
    return meta


def build_caption_table(dataset: Any) -> tuple[list[dict[str, Any]], list[str], np.ndarray, np.ndarray]:
    """Build the 25k caption pool in dataset order without decoding images."""
    table = dataset.data.table.select(["cocoid", "filename", "sentences"]).to_pylist()
    images: list[dict[str, Any]] = []
    captions: list[str] = []
    owners: list[int] = []
    sentence_indices: list[int] = []

    for image_idx, row in enumerate(table):
        sentences = [str(sentence) for sentence in row["sentences"]]
        if len(sentences) != CAPTIONS_PER_IMAGE:
            raise ValueError(f"image {image_idx} has {len(sentences)} captions, expected {CAPTIONS_PER_IMAGE}")
        images.append(
            {
                "image_idx": image_idx,
                "cocoid": int(row["cocoid"]),
                "filename": str(row["filename"]),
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


def caption_positive_sets(
    owners: np.ndarray,
    sentence_indices: np.ndarray,
    num_images: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Relevance sets for Image→Text, Text→Image and Text→Text."""
    caption_matrix = np.arange(num_images * CAPTIONS_PER_IMAGE, dtype=np.int32).reshape(
        num_images, CAPTIONS_PER_IMAGE
    )
    image_to_text = [caption_matrix[i].copy() for i in range(num_images)]
    text_to_image = [np.asarray([owners[i]], dtype=np.int32) for i in range(len(owners))]
    text_to_text = [
        np.delete(caption_matrix[int(owners[i])], int(sentence_indices[i]))
        for i in range(len(owners))
    ]
    return image_to_text, text_to_image, text_to_text


# ---------------------------------------------------------------------------
# Fingerprints and JSON helpers
# ---------------------------------------------------------------------------
def sha256_values(values: Sequence[Any]) -> str:
    """Stable hash of a sequence, including item boundaries and order."""
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def fingerprint(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def save_json(payload: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_identity(model: Any) -> dict[str, Any]:
    """A compact description of the loaded model that is stable across runs."""
    backbone = model[0]
    auto_model = getattr(backbone, "auto_model", None)
    config = getattr(auto_model, "config", None)
    config_bits: dict[str, Any] = {}
    if config is not None:
        for name in (
            "model_type",
            "architectures",
            "hidden_size",
            "num_hidden_layers",
            "vocab_size",
            "max_position_embeddings",
        ):
            value = getattr(config, name, None)
            if value is not None:
                config_bits[name] = value

    prompts = dict(getattr(model, "prompts", {}) or {})
    dimension_getter = getattr(model, "get_embedding_dimension", None)
    if dimension_getter is None:
        dimension_getter = model.get_sentence_embedding_dimension
    return {
        "model_id": MODEL_ID,
        "model_name_or_path": str(getattr(model, "model_name_or_path", MODEL_ID)),
        "embedding_dim": int(dimension_getter()),
        "max_seq_length": int(getattr(model, "max_seq_length", 0)),
        "config": config_bits,
        "prompt_names": sorted(prompts),
        "prompts_sha256": fingerprint(prompts),
    }


def embedding_cache_payload(
    model: Any,
    *,
    kind: str,
    prompt_name: str | None,
    count: int,
    input_sha256: str,
    order: str,
    dtype: str,
    device: str,
) -> dict[str, Any]:
    """Everything that can change the cached vectors belongs in this dict."""
    prompts = dict(getattr(model, "prompts", {}) or {})
    return {
        "cache_version": CACHE_VERSION,
        "model": model_identity(model),
        "kind": kind,
        "count": int(count),
        "input_sha256": input_sha256,
        "order": order,
        "prompt_name": prompt_name,
        "prompt_prefix": prompts.get(prompt_name) if prompt_name else None,
        "max_seq_length": int(model.max_seq_length),
        "dtype": dtype,
        "device": device,
        "normalised_in_float32": True,
        "cache_implementation": "numpy-npy-v1",
    }


def make_cache_meta(payload: dict[str, Any]) -> dict[str, Any]:
    return {"fingerprint": fingerprint(payload), "payload": payload}


def cache_meta_matches(meta_path: Path, expected: dict[str, Any]) -> tuple[bool, str]:
    if not meta_path.is_file():
        return False, "metadata file is missing"
    try:
        stored = read_json(meta_path)
    except Exception as exc:
        return False, f"metadata is unreadable: {exc}"
    if stored.get("fingerprint") != expected["fingerprint"]:
        return False, "fingerprint changed"
    if stored.get("payload") != expected["payload"]:
        return False, "payload changed"
    return True, "ok"


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    array = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(array / norms, dtype=np.float32)


class ImageInputs(Sequence):
    """Lazily decode images so a 5k-image encode never holds all pixels in RAM."""

    def __init__(self, dataset: Any, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int | slice) -> Any:
        if isinstance(item, slice):
            return [self[index] for index in range(*item.indices(len(self)))]
        image = self.dataset[int(self.indices[item])]["url"]
        if image is None:
            raise ValueError(f"image at dataset row {int(self.indices[item])} decoded to None")
        return {"image": image}


def encode_inputs(
    model: Any,
    inputs: Any,
    *,
    kind: str,
    prompt_name: str | None,
    batch_size: int,
) -> np.ndarray:
    """Encode and re-normalise in float32.

    ``SentenceTransformer`` normalises inside the model dtype; bfloat16 leaves
    a small norm error (we observed 0.993--1.004), so normalise again after the
    cast to float32.
    """
    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "normalize_embeddings": False,
        "convert_to_numpy": True,
        "show_progress_bar": True,
    }
    if kind == "text":
        if prompt_name is None:
            raise ValueError("text encoding requires a prompt name")
        kwargs["prompt_name"] = prompt_name
    embeddings = model.encode(inputs, **kwargs)
    return l2_normalize(np.asarray(embeddings, dtype=np.float32))


def embed_in_chunks(
    model: Any,
    inputs: Any,
    chunk_dir: str | Path,
    *,
    meta: dict[str, Any],
    kind: str,
    prompt_name: str | None,
    chunk_size: int,
    batch_size: int,
    force: bool = False,
) -> np.ndarray:
    """Compute an embedding matrix in resumable chunks tied to one fingerprint."""
    chunk_dir = Path(chunk_dir)
    manifest_path = chunk_dir / "manifest.json"
    if force or not manifest_path.is_file() or read_json(manifest_path) != meta:
        if chunk_dir.exists():
            shutil.rmtree(chunk_dir)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        save_json(meta, manifest_path)
    else:
        chunk_dir.mkdir(parents=True, exist_ok=True)

    count = int(meta["payload"]["count"])
    dim = int(meta["payload"]["model"]["embedding_dim"])
    output = np.empty((count, dim), dtype=np.float32)

    for start in range(0, count, chunk_size):
        end = min(count, start + chunk_size)
        chunk_path = chunk_dir / f"chunk_{start:06d}_{end:06d}.npy"
        if chunk_path.is_file() and not force:
            chunk = np.load(chunk_path)
            if chunk.shape == (end - start, dim) and chunk.dtype == np.float32:
                output[start:end] = chunk
                print(f"  chunk {start:>5,}-{end:<5,} loaded from cache", flush=True)
                continue
        t0 = time.time()
        chunk = encode_inputs(
            model,
            inputs[start:end],
            kind=kind,
            prompt_name=prompt_name,
            batch_size=batch_size,
        )
        if chunk.shape != (end - start, dim):
            raise RuntimeError(f"encoder returned {chunk.shape}, expected {(end - start, dim)}")
        np.save(chunk_path, chunk)
        output[start:end] = chunk
        print(
            f"  chunk {start:>5,}-{end:<5,} encoded in {time.time() - t0:6.1f}s",
            flush=True,
        )

    return output


def load_cached_embeddings(
    array_path: str | Path,
    meta_path: str | Path,
    expected_meta: dict[str, Any],
) -> np.ndarray | None:
    """Load an embedding matrix only when its complete payload still matches."""
    array_path = Path(array_path)
    meta_path = Path(meta_path)
    ok, reason = cache_meta_matches(meta_path, expected_meta)
    if not ok:
        print(f"  cache invalid: {reason}", flush=True)
        return None
    if not array_path.is_file():
        print("  cache invalid: array is missing", flush=True)
        return None
    try:
        array = np.load(array_path)
    except Exception as exc:
        print(f"  cache invalid: array is unreadable ({exc})", flush=True)
        return None
    payload = expected_meta["payload"]
    expected_shape = (int(payload["count"]), int(payload["model"]["embedding_dim"]))
    if array.shape != expected_shape or array.dtype != np.float32:
        print(
            f"  cache invalid: shape/dtype is {array.shape}/{array.dtype}, "
            f"expected {expected_shape}/float32",
            flush=True,
        )
        return None
    print(f"  cache hit: {array_path.name} {array.shape}", flush=True)
    return np.ascontiguousarray(array)


def save_embeddings(
    embeddings: np.ndarray,
    array_path: str | Path,
    meta_path: str | Path,
    meta: dict[str, Any],
) -> None:
    array_path = Path(array_path)
    meta_path = Path(meta_path)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = array_path.with_suffix(".tmp.npy")
    np.save(temporary, np.asarray(embeddings, dtype=np.float32))
    temporary.replace(array_path)
    save_json(meta, meta_path)


# ---------------------------------------------------------------------------
# Retrieval and metrics
# ---------------------------------------------------------------------------
def topk_indices_scores(
    query: np.ndarray,
    gallery: np.ndarray,
    k: int,
    *,
    exclude_self: bool = False,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k for L2-normalised matrices.

    ``exclude_self`` assumes query row ``i`` and gallery row ``i`` are the same
    item, and removes that gallery entry before selecting the top-k.
    """
    query = np.ascontiguousarray(query, dtype=np.float32)
    gallery = np.ascontiguousarray(gallery, dtype=np.float32)
    if query.ndim != 2 or gallery.ndim != 2 or query.shape[1] != gallery.shape[1]:
        raise ValueError(f"incompatible matrices: {query.shape} and {gallery.shape}")
    if exclude_self and len(query) != len(gallery):
        raise ValueError("self-exclusion requires aligned query and gallery rows")

    available = len(gallery) - (1 if exclude_self else 0)
    k = int(min(k, available))
    if k < 1:
        raise ValueError("k must be at least 1 after exclusions")

    indices = np.empty((len(query), k), dtype=np.int32)
    scores = np.empty((len(query), k), dtype=np.float32)

    for start in range(0, len(query), chunk_size):
        end = min(len(query), start + chunk_size)
        similarity = query[start:end] @ gallery.T
        if exclude_self:
            rows = np.arange(start, end)
            similarity[np.arange(end - start), rows] = -np.inf
        candidate = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        candidate_scores = np.take_along_axis(similarity, candidate, axis=1)
        order = np.argsort(-candidate_scores, axis=1)
        indices[start:end] = np.take_along_axis(candidate, order, axis=1)
        scores[start:end] = np.take_along_axis(candidate_scores, order, axis=1)

    return indices, scores


def ranking_metrics(
    topk: np.ndarray,
    positives: Sequence[Sequence[int]],
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Recall@k, mAP@K and mean relevant count for a ranked result matrix."""
    if len(topk) != len(positives):
        raise ValueError("one positive set is required per query")
    output: dict[str, float] = {}
    for k in ks:
        kk = min(int(k), topk.shape[1])
        hits = 0
        for row, relevant in enumerate(positives):
            if np.isin(topk[row, :kk], relevant).any():
                hits += 1
        output[f"R@{k}"] = hits / max(1, len(positives))

    average_precisions = []
    for row, relevant in enumerate(positives):
        relevant = np.asarray(relevant, dtype=np.int64)
        if relevant.size == 0:
            average_precisions.append(0.0)
            continue
        flags = np.isin(topk[row], relevant)
        cumulative = np.cumsum(flags)
        precision = cumulative / np.arange(1, len(flags) + 1)
        denominator = min(int(relevant.size), len(flags))
        average_precisions.append(float((precision * flags).sum() / denominator))
    output["mAP@K"] = float(np.mean(average_precisions))
    output["mean_relevant"] = float(np.mean([len(item) for item in positives]))
    output["num_queries"] = int(len(positives))
    return output


def first_relevant_rank(topk: np.ndarray, positives: Sequence[int]) -> np.ndarray:
    """1-based rank of the first relevant item; ``k + 1`` means not retrieved."""
    positives = np.asarray(positives, dtype=np.int64)
    ranks = np.full(len(topk), topk.shape[1] + 1, dtype=np.int32)
    for row in range(len(topk)):
        hits = np.flatnonzero(np.isin(topk[row], positives[row]))
        if hits.size:
            ranks[row] = int(hits[0]) + 1
    return ranks


def ranking_cache_payload(
    query_meta: dict[str, Any],
    gallery_meta: dict[str, Any],
    *,
    k: int,
    exclude_self: bool,
    name: str,
) -> dict[str, Any]:
    return {
        "cache_version": CACHE_VERSION,
        "name": name,
        "query_fingerprint": query_meta["fingerprint"],
        "gallery_fingerprint": gallery_meta["fingerprint"],
        "k": int(k),
        "exclude_self": bool(exclude_self),
        "score": "cosine similarity (float32)",
    }


def load_or_compute_ranking(
    query: np.ndarray,
    gallery: np.ndarray,
    *,
    cache_dir: str | Path,
    name: str,
    query_meta: dict[str, Any],
    gallery_meta: dict[str, Any],
    k: int,
    exclude_self: bool,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], str]:
    """Return ``(indices, scores, meta, status)`` with a content-addressed cache."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = ranking_cache_payload(
        query_meta, gallery_meta, k=k, exclude_self=exclude_self, name=name
    )
    meta = make_cache_meta(payload)
    array_path = cache_dir / f"{name}.npz"
    meta_path = cache_dir / f"{name}.json"

    if not force and array_path.is_file():
        ok, reason = cache_meta_matches(meta_path, meta)
        if ok:
            stored = np.load(array_path)
            indices = stored["indices"]
            scores = stored["scores"]
            if indices.shape == (len(query), k) and scores.shape == (len(query), k):
                print(f"  ranking cache hit: {name}.npz {indices.shape}", flush=True)
                return indices, scores, meta, "loaded"
            reason = f"shape mismatch {indices.shape}/{scores.shape}"
        print(f"  ranking cache invalid: {reason}", flush=True)

    t0 = time.time()
    indices, scores = topk_indices_scores(
        query, gallery, k, exclude_self=exclude_self
    )
    np.savez_compressed(array_path, indices=indices, scores=scores)
    save_json(meta, meta_path)
    print(f"  ranked {len(query):,} queries in {time.time() - t0:.1f}s", flush=True)
    return indices, scores, meta, "computed"


# ---------------------------------------------------------------------------
# Image thumbnails and quality metrics
# ---------------------------------------------------------------------------
def build_thumbnail_cache(
    dataset: Any,
    path: str | Path,
    *,
    size: int = 256,
    force: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode every image once into a disk-backed uint8 thumbnail array."""
    from PIL import Image

    path = Path(path)
    meta_path = path.with_suffix(".json")
    payload = {
        "cache_version": CACHE_VERSION,
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "num_images": len(dataset),
        "size": int(size),
        "channels": 3,
        "dtype": "uint8",
        "order": "dataset row order (same as image embeddings)",
    }
    meta = make_cache_meta(payload)

    if not force and path.is_file():
        ok, reason = cache_meta_matches(meta_path, meta)
        if ok:
            array = np.load(path, mmap_mode="r")
            if array.shape == (len(dataset), size, size, 3) and array.dtype == np.uint8:
                print(f"  thumbnail cache hit: {path.name} {array.shape}", flush=True)
                return array, meta
            reason = f"shape/dtype mismatch {array.shape}/{array.dtype}"
        print(f"  thumbnail cache invalid: {reason}; rebuilding", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.uint8, shape=(len(dataset), size, size, 3)
    )
    t0 = time.time()
    for index in range(len(dataset)):
        image = dataset[index]["url"]
        if image is None:
            raise ValueError(f"image {index} decoded to None")
        image = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        array[index] = np.asarray(image, dtype=np.uint8)
        if (index + 1) % 1000 == 0:
            print(f"  thumbnails {index + 1:,}/{len(dataset):,}", flush=True)
    array.flush()
    save_json(meta, meta_path)
    print(f"  thumbnails built in {time.time() - t0:.1f}s", flush=True)
    return np.load(path, mmap_mode="r"), meta


def compute_brisque_scores(
    thumbnails: np.ndarray,
    path: str | Path,
    *,
    meta_payload: dict[str, Any],
    batch_size: int = 64,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any], str]:
    """BRISQUE for every image, computed once and cached.

    This is a no-reference metric: it does not use the query image.  Lower is
    better.  ``piq`` implements the standard BRISQUE features and pretrained
    SVR; its weights are downloaded once by torch.hub.
    """
    import piq
    import torch

    path = Path(path)
    meta_path = path.with_suffix(".json")
    payload = {
        "cache_version": CACHE_VERSION,
        "implementation": f"piq {piq.__version__} BRISQUE",
        "count": len(thumbnails),
        "size": int(thumbnails.shape[1]),
        "data_range": 1.0,
        "colour_space": "RGB",
        "higher_is_better": False,
        "reference_free": True,
        **meta_payload,
    }
    meta = make_cache_meta(payload)

    if path.is_file():
        ok, reason = cache_meta_matches(meta_path, meta)
        if ok:
            scores = np.load(path)
            if scores.shape == (len(thumbnails),) and scores.dtype == np.float32:
                print(f"  BRISQUE cache hit: {scores.shape}", flush=True)
                return scores, meta, "loaded"
            reason = f"shape/dtype mismatch {scores.shape}/{scores.dtype}"
        print(f"  BRISQUE cache invalid: {reason}; recomputing", flush=True)

    scores = np.empty(len(thumbnails), dtype=np.float32)
    t0 = time.time()
    for start in range(0, len(thumbnails), batch_size):
        end = min(len(thumbnails), start + batch_size)
        batch = np.array(thumbnails[start:end], dtype=np.uint8, copy=True)
        tensor = (
            torch.from_numpy(batch)
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            .div_(255.0)
            .to(device)
        )
        with torch.no_grad():
            values = piq.brisque(tensor, data_range=1.0, reduction="none")
        scores[start:end] = values.detach().cpu().numpy().astype(np.float32)
    np.save(path, scores)
    save_json(meta, meta_path)
    print(f"  BRISQUE computed in {time.time() - t0:.1f}s", flush=True)
    return scores, meta, "computed"


def ssim_psnr_table(
    thumbnails: np.ndarray,
    query_indices: np.ndarray,
    retrieved_indices: np.ndarray,
    *,
    label: str,
) -> dict[str, np.ndarray]:
    """Full-reference SSIM and PSNR for aligned query/retrieved pairs."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    import gc

    query_indices = np.asarray(query_indices, dtype=np.int64)
    retrieved_indices = np.asarray(retrieved_indices, dtype=np.int64)
    if query_indices.shape != retrieved_indices.shape:
        raise ValueError("query and retrieved index arrays must have the same shape")

    ssim = np.empty(query_indices.size, dtype=np.float32)
    psnr = np.empty(query_indices.size, dtype=np.float32)
    t0 = time.time()
    gc.collect()
    for i, (query_idx, retrieved_idx) in enumerate(zip(query_indices, retrieved_indices)):
        for attempt in range(3):
            reference = None
            candidate = None
            try:
                reference = np.asarray(thumbnails[int(query_idx)])
                candidate = np.asarray(thumbnails[int(retrieved_idx)])
                ssim[i] = structural_similarity(
                    reference,
                    candidate,
                    channel_axis=-1,
                    data_range=255,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                )
                psnr[i] = peak_signal_noise_ratio(reference, candidate, data_range=255)
                break
            except MemoryError:
                reference = None
                candidate = None
                gc.collect()
                if attempt == 2:
                    raise
                print(
                    f"  {label}: MemoryError at pair {i + 1:,}; "
                    "retrying after garbage collection",
                    flush=True,
                )
        if (i + 1) % 1000 == 0:
            gc.collect()
        if (i + 1) % 2500 == 0:
            print(f"  {label}: {i + 1:,}/{query_indices.size:,}", flush=True)
    print(f"  {label}: {query_indices.size:,} pairs in {time.time() - t0:.1f}s", flush=True)
    return {"ssim": ssim, "psnr": psnr}


def load_or_compute_ssim_psnr(
    thumbnails: np.ndarray,
    query_indices: np.ndarray,
    retrieved_indices: np.ndarray,
    *,
    cache_path: str | Path,
    label: str,
    thumbnail_meta: dict[str, Any] | None = None,
    force: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    """Full-reference SSIM/PSNR with a cache keyed by the exact pairs.

    The 25,000-pair tables take minutes to compute, so the result is stored
    next to the other quality artifacts and reused when the thumbnail array
    and both index arrays are unchanged.
    """
    cache_path = Path(cache_path)
    meta_path = cache_path.with_suffix(".json")
    query_indices = np.asarray(query_indices, dtype=np.int64)
    retrieved_indices = np.asarray(retrieved_indices, dtype=np.int64)

    payload = {
        "cache_version": CACHE_VERSION,
        "label": label,
        "count": int(query_indices.size),
        "thumbnail_fingerprint": (
            thumbnail_meta.get("fingerprint") if thumbnail_meta else None
        ),
        "thumbnail_shape": list(thumbnails.shape),
        "query_sha256": sha256_values(query_indices.tolist()),
        "retrieved_sha256": sha256_values(retrieved_indices.tolist()),
        "implementation": "skimage.metrics SSIM / PSNR",
        "ssim": {
            "channel_axis": -1,
            "data_range": 255,
            "gaussian_weights": True,
            "sigma": 1.5,
            "use_sample_covariance": False,
        },
        "psnr": {"data_range": 255},
        "dtype": "float32",
    }
    meta = make_cache_meta(payload)

    if not force and cache_path.is_file():
        ok, reason = cache_meta_matches(meta_path, meta)
        if ok:
            stored = np.load(cache_path)
            ssim = stored["ssim"]
            psnr = stored["psnr"]
            if (
                ssim.shape == (query_indices.size,)
                and psnr.shape == (query_indices.size,)
                and ssim.dtype == np.float32
                and psnr.dtype == np.float32
            ):
                print(f"  {label} quality cache hit: {ssim.shape}", flush=True)
                return {"ssim": ssim, "psnr": psnr}, meta, "loaded"
            reason = f"shape/dtype mismatch {ssim.shape}/{psnr.shape}"
        print(f"  {label} quality cache invalid: {reason}; recomputing", flush=True)

    result = ssim_psnr_table(thumbnails, query_indices, retrieved_indices, label=label)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, ssim=result["ssim"], psnr=result["psnr"])
    temporary.replace(cache_path)
    save_json(meta, meta_path)
    return result, meta, "computed"


def random_neighbour_table(
    num_queries: int,
    num_gallery: int,
    k: int,
    *,
    seed: int = 2026,
) -> np.ndarray:
    """Uniform random gallery indices, excluding the query itself."""
    rng = np.random.default_rng(seed)
    output = np.empty((num_queries, k), dtype=np.int32)
    for query in range(num_queries):
        pool = rng.integers(0, num_gallery - 1, size=k)
        output[query] = np.where(pool >= query, pool + 1, pool)
    return output


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _load_pyplot():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#d0d4d9",
            "axes.linewidth": 0.8,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "font.family": "DejaVu Sans",
            "text.color": "#1b1f24",
            "xtick.color": "#4a5058",
            "ytick.color": "#4a5058",
        }
    )
    return plt


def _wrap(text: str, width: int, indent: str = "") -> str:
    import textwrap

    return textwrap.fill(
        str(text),
        width=width,
        initial_indent="",
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _draw_image(ax: Any, dataset: Any, image_idx: int, title: str, color: str = "#1b1f24") -> None:
    image = dataset[int(image_idx)]["url"]
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=9, color=color, pad=4, loc="left")


def plot_i2t_panel(
    dataset: Any,
    images: list[dict[str, Any]],
    captions: list[str],
    owners: np.ndarray,
    topk: np.ndarray,
    scores: np.ndarray,
    query_indices: Sequence[int],
    *,
    display_k: int = 5,
    output_path: str | Path | None = None,
    title: str = "Image → Text · zero-shot retrieval with EmbeddingGemma 2",
) -> Any:
    plt = _load_pyplot()
    query_indices = list(query_indices)
    display_k = min(int(display_k), topk.shape[1])
    fig = plt.figure(figsize=(15.5, 3.0 * len(query_indices)))
    grid = fig.add_gridspec(len(query_indices), 1, hspace=0.30, top=0.93, bottom=0.02, left=0.01, right=0.99)

    for row, query_idx in enumerate(query_indices):
        inner = grid[row].subgridspec(1, 3, width_ratios=[0.85, 1.25, 2.15], wspace=0.04)

        ax_image = fig.add_subplot(inner[0])
        _draw_image(
            ax_image,
            dataset,
            query_idx,
            f"Query image #{query_idx}\nCOCO {images[query_idx]['cocoid']}",
        )

        ax_query = fig.add_subplot(inner[1])
        ax_query.axis("off")
        ax_query.set_ylim(0, 1)
        query_lines = [
            _wrap(caption, 54, indent="   ")
            for caption in dataset[int(query_idx)]["sentences"]
        ]
        ax_query.text(
            0.0,
            1.0,
            "Query image captions\n" + "\n".join(f"• {line}" for line in query_lines),
            va="top",
            ha="left",
            fontsize=7.8,
            linespacing=1.45,
            color="#30363d",
        )

        ax_retrieved = fig.add_subplot(inner[2])
        ax_retrieved.axis("off")
        ax_retrieved.set_ylim(0, 1)
        same_image = 0
        y = 1.0
        ax_retrieved.text(
            0.0,
            y,
            f"Retrieved captions (top {display_k})",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#1b1f24",
        )
        y -= 0.075
        for rank in range(display_k):
            caption_idx = int(topk[query_idx, rank])
            is_same = int(owners[caption_idx]) == query_idx
            same_image += int(is_same)
            marker = "✓ belongs to query image" if is_same else f"· image {images[int(owners[caption_idx])]['cocoid']}"
            prefix = f"#{rank + 1}   {float(scores[query_idx, rank]):.3f}   "
            wrapped = _wrap(captions[caption_idx], 68, indent=" " * (len(prefix) + 2))
            color = "#116b37" if is_same else "#24292f"
            ax_retrieved.text(
                0.0,
                y,
                prefix + wrapped + "\n" + " " * (len(prefix) + 2) + marker,
                va="top",
                ha="left",
                fontsize=7.8,
                linespacing=1.35,
                color=color,
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    facecolor="#e8f7ee" if is_same else "none",
                    edgecolor="none",
                ),
            )
            y -= 0.058 * (wrapped.count("\n") + 2) + 0.012
        ax_retrieved.text(
            0.0,
            0.0,
            f"{same_image}/{display_k} retrieved captions belong to the query image",
            va="bottom",
            fontsize=7.2,
            color="#5b6570",
            style="italic",
        )

    fig.suptitle(
        title,
        fontsize=13,
        fontweight="bold",
        x=0.01,
        ha="left",
        y=0.995,
    )
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_t2i_panel(
    dataset: Any,
    images: list[dict[str, Any]],
    captions: list[str],
    owners: np.ndarray,
    topk: np.ndarray,
    scores: np.ndarray,
    caption_indices: Sequence[int],
    *,
    display_k: int = 5,
    output_path: str | Path | None = None,
    title: str = "Text → Image · zero-shot retrieval with EmbeddingGemma 2",
) -> Any:
    plt = _load_pyplot()
    import matplotlib.patches as patches

    caption_indices = list(caption_indices)
    display_k = min(int(display_k), topk.shape[1])
    fig = plt.figure(figsize=(16, 2.9 * len(caption_indices)))
    grid = fig.add_gridspec(
        len(caption_indices), 1, hspace=0.34, top=0.93, bottom=0.02, left=0.01, right=0.99
    )

    for row, caption_idx in enumerate(caption_indices):
        true_image = int(owners[caption_idx])
        retrieved = [int(value) for value in topk[caption_idx, :display_k]]
        missed = true_image not in retrieved
        columns = display_k + (1 if missed else 0)
        inner = grid[row].subgridspec(2, columns, height_ratios=[0.32, 1.0], hspace=0.03, wspace=0.03)

        ax_title = fig.add_subplot(inner[0, :])
        ax_title.axis("off")
        ax_title.text(
            0.0,
            1.0,
            f"Query caption · image {images[true_image]['cocoid']} · caption {int(caption_indices[row]) % 5 + 1}/5",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#5b6570",
        )
        ax_title.text(
            0.0,
            0.55,
            _wrap(f"“{captions[caption_idx]}”", 150),
            va="top",
            fontsize=9.2,
            color="#1b1f24",
        )

        for column in range(display_k):
            image_idx = retrieved[column]
            ax = fig.add_subplot(inner[1, column])
            is_true = image_idx == true_image
            _draw_image(
                ax,
                dataset,
                image_idx,
                f"#{column + 1} · {float(scores[caption_idx, column]):.3f}",
                color="#116b37" if is_true else "#1b1f24",
            )
            ax.text(
                0.0,
                -0.04,
                f"COCO {images[image_idx]['cocoid']}" + ("  ✓ ground truth" if is_true else ""),
                transform=ax.transAxes,
                va="top",
                fontsize=7.2,
                color="#116b37" if is_true else "#5b6570",
            )
            if is_true:
                ax.add_patch(
                    patches.Rectangle(
                        (0, 0), 1, 1, transform=ax.transAxes, fill=False,
                        edgecolor="#159447", linewidth=3.2, clip_on=False,
                    )
                )

        if missed:
            ax = fig.add_subplot(inner[1, display_k])
            _draw_image(
                ax,
                dataset,
                true_image,
                "ground truth",
                color="#b54708",
            )
            ax.text(
                0.0,
                -0.04,
                f"COCO {images[true_image]['cocoid']} · not in top {display_k}",
                transform=ax.transAxes,
                va="top",
                fontsize=7.2,
                color="#b54708",
            )
            ax.add_patch(
                patches.Rectangle(
                    (0, 0), 1, 1, transform=ax.transAxes, fill=False,
                    edgecolor="#f0b429", linewidth=2.0, linestyle="--", clip_on=False,
                )
            )

    fig.suptitle(
        title,
        fontsize=13,
        fontweight="bold",
        x=0.01,
        ha="left",
        y=0.995,
    )
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_t2t_panel(
    dataset: Any,
    images: list[dict[str, Any]],
    captions: list[str],
    owners: np.ndarray,
    sentence_indices: np.ndarray,
    topk: np.ndarray,
    scores: np.ndarray,
    caption_indices: Sequence[int],
    *,
    display_k: int = 5,
    output_path: str | Path | None = None,
    title: str = "Text → Text · zero-shot retrieval with EmbeddingGemma 2",
) -> Any:
    plt = _load_pyplot()
    caption_indices = list(caption_indices)
    display_k = min(int(display_k), topk.shape[1])
    caption_matrix = np.arange(len(owners), dtype=np.int32).reshape(-1, CAPTIONS_PER_IMAGE)
    fig = plt.figure(figsize=(15.5, 3.0 * len(caption_indices)))
    grid = fig.add_gridspec(len(caption_indices), 1, hspace=0.30, top=0.93, bottom=0.02, left=0.01, right=0.99)

    for row, caption_idx in enumerate(caption_indices):
        query_image = int(owners[caption_idx])
        siblings = caption_matrix[query_image]
        inner = grid[row].subgridspec(1, 3, width_ratios=[0.7, 1.45, 2.0], wspace=0.04)

        ax_image = fig.add_subplot(inner[0])
        _draw_image(
            ax_image,
            dataset,
            query_image,
            f"Image #{query_image}\nCOCO {images[query_image]['cocoid']}",
        )

        ax_query = fig.add_subplot(inner[1])
        ax_query.axis("off")
        ax_query.set_ylim(0, 1)
        ax_query.text(
            0.0,
            1.0,
            "Query caption\n" + _wrap(f"“{captions[caption_idx]}”", 55, indent="  "),
            va="top",
            fontsize=8.4,
            linespacing=1.45,
            color="#1b1f24",
        )
        sibling_lines = []
        for sibling in siblings:
            if int(sibling) == int(caption_idx):
                continue
            sibling_lines.append(_wrap(f"✓ {captions[int(sibling)]}", 58, indent="   "))
        ax_query.text(
            0.0,
            0.58,
            "Sibling captions (query excluded)\n" + "\n".join(sibling_lines),
            va="top",
            fontsize=7.4,
            linespacing=1.35,
            color="#116b37",
        )

        ax_retrieved = fig.add_subplot(inner[2])
        ax_retrieved.axis("off")
        ax_retrieved.set_ylim(0, 1)
        hits = 0
        y = 1.0
        ax_retrieved.text(
            0.0,
            y,
            f"Retrieved captions (top {display_k})",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#1b1f24",
        )
        y -= 0.075
        for rank in range(display_k):
            retrieved_idx = int(topk[caption_idx, rank])
            is_sibling = int(owners[retrieved_idx]) == query_image
            hits += int(is_sibling)
            marker = "✓ same image" if is_sibling else f"· image {images[int(owners[retrieved_idx])]['cocoid']}"
            prefix = f"#{rank + 1}   {float(scores[caption_idx, rank]):.3f}   "
            wrapped = _wrap(captions[retrieved_idx], 68, indent=" " * (len(prefix) + 2))
            ax_retrieved.text(
                0.0,
                y,
                prefix + wrapped + "\n" + " " * (len(prefix) + 2) + marker,
                va="top",
                ha="left",
                fontsize=7.8,
                linespacing=1.35,
                color="#116b37" if is_sibling else "#24292f",
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    facecolor="#e8f7ee" if is_sibling else "none",
                    edgecolor="none",
                ),
            )
            y -= 0.058 * (wrapped.count("\n") + 2) + 0.012
        ax_retrieved.text(
            0.0,
            0.0,
            f"{hits}/{display_k} retrieved captions come from the query image",
            va="bottom",
            fontsize=7.2,
            color="#5b6570",
            style="italic",
        )

    fig.suptitle(
        title,
        fontsize=13,
        fontweight="bold",
        x=0.01,
        ha="left",
        y=0.995,
    )
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_i2i_panel(
    dataset: Any,
    images: list[dict[str, Any]],
    topk: np.ndarray,
    scores: np.ndarray,
    query_indices: Sequence[int],
    *,
    display_k: int = 5,
    quality: dict[str, np.ndarray] | None = None,
    output_path: str | Path | None = None,
    title: str = "Image → Image · zero-shot nearest neighbours with EmbeddingGemma 2",
) -> Any:
    plt = _load_pyplot()
    query_indices = list(query_indices)
    display_k = min(int(display_k), topk.shape[1])
    fig = plt.figure(figsize=(16, 3.0 * len(query_indices)))
    grid = fig.add_gridspec(len(query_indices), 1, hspace=0.30, top=0.93, bottom=0.02, left=0.01, right=0.99)

    for row, query_idx in enumerate(query_indices):
        inner = grid[row].subgridspec(1, display_k + 1, width_ratios=[1.05] + [1.0] * display_k, wspace=0.04)
        ax_query = fig.add_subplot(inner[0])
        _draw_image(
            ax_query,
            dataset,
            query_idx,
            f"Query image #{query_idx}\nCOCO {images[query_idx]['cocoid']}",
        )
        for column in range(display_k):
            image_idx = int(topk[query_idx, column])
            ax = fig.add_subplot(inner[column + 1])
            _draw_image(
                ax,
                dataset,
                image_idx,
                f"#{column + 1} · {float(scores[query_idx, column]):.3f}",
            )
            subtitle = f"COCO {images[image_idx]['cocoid']}"
            if quality is not None:
                key = (row, column)
                subtitle += (
                    f"\nSSIM {quality['ssim'][key]:.3f} · PSNR {quality['psnr'][key]:.1f} dB"
                )
            ax.text(
                0.0,
                -0.04,
                subtitle,
                transform=ax.transAxes,
                va="top",
                fontsize=7.2,
                color="#5b6570",
            )

    fig.suptitle(
        title + (" · full-reference scores vs the query" if quality is not None else ""),
        fontsize=13,
        fontweight="bold",
        x=0.01,
        ha="left",
        y=0.995,
    )
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_metric_summary(metrics: dict[str, dict[str, float]], output_path: str | Path | None = None) -> Any:
    plt = _load_pyplot()
    directions = ["Image → Text", "Text → Image", "Text → Text"]
    keys = ["R@1", "R@5", "R@10", "mAP@K"]
    labels = ["R@1", "R@5", "R@10", "mAP@10"]
    colours = ["#1d4ed8", "#3b82f6", "#93c5fd", "#0f766e"]
    values = np.asarray([[metrics[name][key] for key in keys] for name in directions])

    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    x = np.arange(len(directions))
    width = 0.19
    for offset, (label, colour) in enumerate(zip(labels, colours)):
        bars = ax.bar(
            x + (offset - 1.5) * width,
            values[:, offset],
            width,
            label=label,
            color=colour,
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, value in zip(bars, values[:, offset]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#30363d",
            )
    ax.set_xticks(x, directions)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("score")
    ax.set_title("Zero-shot retrieval on COCO test · 5,000 images / 25,000 captions")
    ax.grid(axis="y", color="#e6e8eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_i2i_quality(
    names: Sequence[str],
    ssim: dict[str, np.ndarray],
    psnr: dict[str, np.ndarray],
    brisque: dict[str, np.ndarray],
    output_path: str | Path | None = None,
) -> Any:
    """Three panels; the BRISQUE panel is explicitly separated from full-reference."""
    plt = _load_pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    ranks = np.arange(1, len(names) + 1)

    for ax, values, title, colour, ylabel in (
        (axes[0], ssim, "SSIM vs the query image", "#1d4ed8", "SSIM (higher is better)"),
        (axes[1], psnr, "PSNR vs the query image", "#0f766e", "PSNR dB (higher is better)"),
    ):
        means = np.asarray([values[name].mean() for name in names])
        stds = np.asarray([values[name].std() for name in names])
        ax.errorbar(ranks, means, yerr=stds, marker="o", markersize=5, linewidth=2, color=colour, capsize=3)
        ax.set_xticks(ranks, [f"rank {r}" for r in ranks])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("retrieved image")
        ax.grid(color="#e6e8eb", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    means = np.asarray([brisque[name].mean() for name in names])
    stds = np.asarray([brisque[name].std() for name in names])
    axes[2].set_facecolor("#fff7ed")
    axes[2].errorbar(ranks, means, yerr=stds, marker="s", markersize=5, linewidth=2, color="#c2410c", capsize=3)
    axes[2].set_xticks(ranks, [f"rank {r}" for r in ranks])
    axes[2].set_title("BRISQUE of the retrieved image\n(no-reference · independent of the query)")
    axes[2].set_ylabel("BRISQUE (lower is better)")
    axes[2].set_xlabel("retrieved image")
    axes[2].grid(color="#f3d9c4", linewidth=0.8)
    axes[2].set_axisbelow(True)
    for spine in ("top", "right"):
        axes[2].spines[spine].set_visible(False)

    fig.suptitle(
        "Image → Image quality · full-reference on the left, no-reference on the right",
        fontsize=12,
        fontweight="bold",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig

