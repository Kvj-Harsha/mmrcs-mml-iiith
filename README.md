# Multimodal Media Retrieval and Captioning

IIITH capstone project (CV-06).

This bundle contains two deliverables:

1. **Zero-shot retrieval** on the full **5,000-image Karpathy COCO test split** with [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2): all four retrieval directions, qualitative panels, retrieval metrics, and Image → Image quality scoring.
2. **Fine-tuning** on a deduplicated COCO val2014 training subset with a frozen EmbeddingGemma 2 backbone and trainable retrieval adapters, selected on validation and evaluated on test after selection.

## Folder contents

| Path | What it is |
|---|---|
| `notebooks/00_zero_shot_retrieval.ipynb` | **Executed zero-shot deliverable**: retrieval panels followed by evaluation |
| `notebooks/01_fine_tune_retrieval.ipynb` | **Executed fine-tuning deliverable**: split audit, adapter training, validation sweep, test evaluation |
| `src/zero_shot_utils.py` | Retrieval, cache fingerprints, metrics, quality scoring, plotting |
| `src/fine_tune_utils.py` | Adapter model, contrastive loss, hard negatives, training loop, evaluation, plots |
| `src/precompute_fine_tune_embeddings.py` | Resumable one-time cache builder for the frozen backbone |
| `src/materialise_coco_dataset.py` | One-time COCO test materialisation CLI |
| `data/zero_shot/zero_shot_images_5k_test/` | Materialised 5,000-image test split, 5 captions each |
| `data/coco/` | COCO val2014-derived train/val/test splits and preprocessing outputs used by fine-tuning |
| `pyproject.toml`, `uv.lock` | Reproducible CUDA environment |
| `results/zero_shot_retrieval/full/` | Zero-shot metrics, figures, caches |
| `results/fine_tune_retrieval/full/` | Fine-tuning checkpoint, metrics, figures, summary |
| `results/fine_tune_retrieval/embeddings/` | Fingerprinted frozen embeddings shared by fine-tuning runs |

The week-1 EDA notebooks, week-2 retrieval deliverable, archive, and downloaded COCO archives were removed to keep this a week-3-only bundle.

## Results

Model: `google/embeddinggemma-2`, 768-d, bfloat16, CUDA, no quantization.
Split: Karpathy `test`, **5,000 images** and **25,000 captions** (5 per image).

| Direction | Queries | Relevant/query | R@1 | R@5 | R@10 | mAP@10 |
|---|---:|---:|---:|---:|---:|---:|
| Image → Text | 5,000 | 5 captions | 0.7044 | 0.8852 | 0.9372 | 0.4997 |
| Text → Image | 25,000 | 1 image | 0.5765 | 0.8028 | 0.8706 | 0.6728 |
| Text → Text | 25,000 | 4 sibling captions | 0.4284 | 0.6538 | 0.7434 | 0.3058 |

Image/caption alignment: **0.7440** paired cosine vs **0.5689** for shuffled pairs.

Image → Image has no labelled positive, so it is evaluated with full-reference **SSIM** and **PSNR** against the query image, plus **BRISQUE** as a separate no-reference score. A uniform random-retrieval baseline with the same number of non-self pairs is reported alongside the retrieved results.

Full-reference, top 5 retrieved images per query, 5,000 queries:

| Rank | SSIM | PSNR (dB) |
|---|---:|---:|
| 1 | 0.1810 ± 0.1140 | 9.27 ± 1.83 |
| 2 | 0.1762 ± 0.1094 | 9.19 ± 1.81 |
| 3 | 0.1762 ± 0.1081 | 9.12 ± 1.77 |
| 4 | 0.1747 ± 0.1074 | 9.09 ± 1.76 |
| 5 | 0.1730 ± 0.1052 | 9.07 ± 1.76 |
| random baseline | 0.1515 ± 0.0780 | 8.53 ± 1.59 |

No-reference BRISQUE (lower is better; **not** combined with SSIM/PSNR):

| Group | BRISQUE |
|---|---:|
| rank 1 retrieved | 15.95 ± 11.77 |
| rank 2 retrieved | 15.97 ± 12.01 |
| rank 3 retrieved | 15.49 ± 11.35 |
| rank 4 retrieved | 15.75 ± 11.50 |
| rank 5 retrieved | 15.83 ± 11.63 |
| all images | 15.90 ± 11.70 |
| random baseline | 15.88 ± 11.68 |

Retrieved neighbours score above the random baseline on SSIM and PSNR, but both full-reference scores are low in absolute terms: the embedding space groups images by semantic content, not pixel appearance. BRISQUE is essentially flat across ranks, so it is reported separately and not used to praise or penalise the retrieval.

## Fine-tuning

`notebooks/01_fine_tune_retrieval.ipynb` adds a separate, reproducible fine-tuning workflow. It does **not** modify the zero-shot deliverable.

### Method and why

The 740M-parameter EmbeddingGemma 2 backbone stays **frozen**. Three residual adapters (image, document caption, query caption) are trained on cached 768-d backbone embeddings with a symmetric InfoNCE objective:

- in-batch negatives;
- four hard negatives per row, sampled from a top-32 frozen-image neighbour pool;
- a small caption query→document auxiliary term;
- a learnable temperature with its own learning rate;
- adapter LR `3e-5` (one `1e-4` variant in the sweep) and temperature LR `1e-5`, with batch size 512, AdamW, cosine schedule, and early stopping.

The adapters' final linear layer is zero-initialised, so a fresh adapter is exactly the identity and training starts at the zero-shot solution. The frozen identity model is scored as **epoch 0** and kept as a selection floor, so the selected checkpoint can never be worse than zero-shot on validation by construction. An earlier aggressive learning-rate schedule overfit inside one epoch; it was discarded and is disclosed in the results block below. Full-backbone fine-tuning is not practical here: the model has 740M parameters and the machine has 8 GB of VRAM, while the available training subset has 30,496 images. Adapter tuning is the largest update that fits the hardware and still uses the full available training subset. It is reported as **adapter fine-tuning**, not as full-backbone fine-tuning.

### Data and leakage control

| Split | Images | Captions | Use |
|---|---:|---:|---|
| train | 30,496 | 152,480 | adapter training |
| validation | 4,998 | 24,990 | hyperparameter/checkpoint selection only |
| test | 5,000 | 25,000 | final evaluation after selection |

The pairwise COCO-id overlap is asserted to be zero in the notebook. Local caption JSON files occasionally contain six or seven captions for an image; the first five are kept so every split and the zero-shot baseline use the same 5-caption retrieval protocol. Test images or captions are never used for training or model selection.

The 30,496-image training split is the remainder of COCO val2014 after holding out the 4,998 validation and 5,000 test images and removing near-duplicates across splits. It is a subset of the standard Karpathy train split, not the full ~113k-image Karpathy train set. The test evaluation is disjoint, but the adapter is trained on less data than the standard Karpathy protocol.

### Artifacts

The fine-tuning run writes:

- `checkpoints/best_adapters.pt` — selected adapter state and full metadata;
- `metrics/validation_sweep.json`, `metrics/test_metrics.json`, `metrics/comparison.json`;
- `metrics/test_rankings.npz` — top-10 rankings for every test direction;
- `figures/` — training curves, metric comparison, alignment histogram, qualitative panels;
- `summary.json` and `README.md` inside `results/fine_tune_retrieval/full/`.

The frozen-backbone embedding cache is shared across runs under `results/fine_tune_retrieval/embeddings/` and keyed by model, split, prompt, input order, dtype and device. The first run is dominated by encoding the 30,496 train images (roughly an hour on the RTX 4060 Laptop GPU); later runs reuse the cache. Adapter training itself is fast on the cached vectors — the five-configuration sweep completed in about 1.3 minutes of optimizer time here.

<!-- FINE_TUNE_RESULTS_START -->
### Results

Selected run: **`hard_negatives_text_aux`**, best epoch 26, 4,728,580 trainable parameters (the frozen backbone is unchanged). The frozen identity model (validation score 0.6460) is included as epoch 0, so validation selection cannot fall below the zero-shot baseline.

Model selection used the validation split only. The test numbers below come from the final validation-selected rerun; the test split was not used for training or hyperparameter choice.

**Reading the metrics.** Image→Text has five relevant captions per image, so its R@1 is "any of five", not exact-caption accuracy; Text→Image is the strict single-positive direction; Text→Text uses four sibling captions and is an auxiliary diagnostic, not a standard COCO image–text benchmark. Raw R@k is not comparable across rows.

| Direction | Metric | Zero-shot | Fine-tuned | Delta |
|---|---:|---:|---:|---:|
| Image → Text | R@1 | 0.7044 | 0.7222 | +0.0178 |
| Image → Text | R@5 | 0.8852 | 0.9124 | +0.0272 |
| Image → Text | R@10 | 0.9372 | 0.9540 | +0.0168 |
| Image → Text | mAP@10 | 0.4997 | 0.5366 | +0.0369 |
| Text → Image | R@1 | 0.5765 | 0.5774 | +0.0009 |
| Text → Image | R@5 | 0.8028 | 0.8137 | +0.0108 |
| Text → Image | R@10 | 0.8706 | 0.8825 | +0.0119 |
| Text → Image | mAP@10 | 0.6728 | 0.6780 | +0.0052 |
| Text → Text | R@1 | 0.4284 | 0.4684 | +0.0399 |
| Text → Text | R@5 | 0.6538 | 0.6855 | +0.0316 |
| Text → Text | R@10 | 0.7434 | 0.7690 | +0.0255 |
| Text → Text | mAP@10 | 0.3058 | 0.3454 | +0.0396 |

Paired bootstrap over test queries (2,000 resamples per direction, fine-tuned vs the recomputed frozen model on identical cached inputs):

| Direction | Delta | 95% CI | P(improved) |
|---|---:|---:|---:|
| Image → Text R@1 | +0.0158 | [+0.0036, +0.0276] | 0.993 |
| Text → Image R@1 | +0.0005 | [-0.0040, +0.0050] | 0.572 |
| Text → Text R@1 | +0.0373 | [+0.0331, +0.0416] | 1.000 |

The table uses the published zero-shot baseline for continuity with the zero-shot deliverable. The paired bootstrap uses the frozen model recomputed on the same test cache (I2T R@1 0.7064, T2I R@1 0.5768, T2T R@1 0.4311), so its deltas are slightly smaller and are the like-for-like comparison.

Alignment after fine-tuning: paired image/caption cosine 0.6525 vs shuffled 0.0005; caption query/document 0.9471. Image → Image has no COCO ground-truth neighbour labels, so it is reported only as cosine statistics (top-1 0.6679, top-5 0.6084).

**Run history.** An initial high-learning-rate sweep collapsed on validation (every configuration peaked at epoch 1 and underperformed the frozen model) and was discarded; none of its numbers are reported here. That discarded run had already touched the test split, so the final evaluation is the second test pass in this project, but it is the only pass for the reported artifact. The final sweep uses the stable low-LR regime and the epoch-0 identity floor described above.

Full table, validation sweep, checkpoint, ranking dumps and figures: `results/fine_tune_retrieval/full/`. The executed workflow is `notebooks/01_fine_tune_retrieval.ipynb`.
<!-- FINE_TUNE_RESULTS_END -->

## Setup

The environment is managed by `uv`; `pyproject.toml` and `uv.lock` are the source of truth:

```bash
uv sync
```

This creates `.venv` with Python 3.12 and the pinned CUDA 13.0 build of PyTorch (2.11.0). Register the project kernel once so editors cannot fall back to a system Python:

```bash
uv run python -m ipykernel install --user --name mmrcs-week3 --display-name "Python 3.12 (MMRCS Week 3)"
```

Then run either notebook through `uv`:

```bash
uv run jupyter lab notebooks/00_zero_shot_retrieval.ipynb
uv run jupyter lab notebooks/01_fine_tune_retrieval.ipynb

# or headlessly
uv run python -m nbconvert --to notebook --execute --inplace \
  notebooks/00_zero_shot_retrieval.ipynb \
  --ExecutePreprocessor.timeout=7200

uv run python -m nbconvert --to notebook --execute --inplace \
  notebooks/01_fine_tune_retrieval.ipynb \
  --ExecutePreprocessor.timeout=14400
```

The first fine-tuning run encodes the frozen backbone once. That cache can also be built directly, with resumable chunks:

```bash
uv run python src/precompute_fine_tune_embeddings.py --splits train,val,test \
  --image-batch-size 32 --image-chunk-size 128
```

The 128-image chunks and batch size 32 keep peak host memory low enough for a 16 GB laptop. The job is resumable, so if it is interrupted it continues from the last saved chunk; the notebook refuses to start while the job holds `embeddings/.precompute.lock`.

The workspace settings in `.vscode/settings.json` point VS Code at `.venv` and hide the parent/system Python environments. Select the kernel **Python 3.12 (MMRCS Week 3)** (`mmrcs-week3`) from the kernel picker and restart the kernel after `uv sync`; otherwise the notebook may run under a system Python that does not have `datasets`, `torch`, or the other dependencies.

Results were produced with Python 3.12.7, PyTorch 2.11.0 (CUDA 13.0), torchvision 0.26.0, Transformers 5.23.0, Sentence-Transformers 6.3.0, `datasets` 5.2.0, `piq` 0.8.0, and scikit-image 0.26.0 on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB).

## Reproducing the run

The materialised dataset is already in `data/zero_shot/zero_shot_images_5k_test/`. If it is missing, rebuild it once:

```bash
uv run python src/materialise_coco_dataset.py
```

The CLI downloads `yerevann/coco-karpathy` split `test`, casts `url` to `datasets.Image()`, keeps the first five captions of every row, writes the decoded images back as bytes, and saves a self-contained local dataset. Ten raw rows carry six captions; trimming them gives exactly **5,000 × 5 = 25,000** captions.

Then execute the notebook. The run:

- encodes all 5,000 images and 25,000 captions on CUDA in bfloat16, with no quantization;
- caches image/caption embeddings, rankings, thumbnails, BRISQUE, and SSIM/PSNR tables under `results/zero_shot_retrieval/full/`;
- renders four qualitative retrieval panels **before** computing evaluation metrics;
- writes `metrics.json`, `i2i_quality_summary.json`, `quality/i2i_quality_pairs.csv`, `quality/brisque_per_image.csv`, seven figures, and a compact `README.md`.

The first run is dominated by encoding 5,000 images (roughly 15–20 minutes on the RTX 4060 Laptop GPU). Later runs reuse the caches. Changing the model, inputs or their order, prompt, `max_seq_length`, dtype, or device invalidates the embedding caches; changing `TOP_K` or `exclude_self` invalidates the ranking caches.

On Windows, materialisation runs in `src/materialise_coco_dataset.py` rather than directly in a notebook cell. A notebook cannot safely start `datasets.map(num_proc=16)` because child processes re-import the notebook; the CLI has a proper `if __name__ == "__main__":` guard.

## Data layout

`data/` is git-ignored.

```text
data/
├── coco/                                           earlier COCO splits
│   ├── train/  val/  test/                         images, captions, objects
│   ├── retrieval/subset_10_classes.json
│   ├── analysis/                                   week-1 EDA tables
│   ├── vocab.json  preprocess_config.json
│   └── removed_duplicates.json
└── zero_shot/                                      week-3 dataset
    ├── zero_shot_images_5k_test/                   materialised Arrow dataset
    └── zero_shot_images_5k_test.meta.json          source counts and fingerprints
```

Only `data/zero_shot/zero_shot_images_5k_test/` is read by the notebook. `data/coco/` is retained from the earlier project stage and can be deleted if the space is needed.
