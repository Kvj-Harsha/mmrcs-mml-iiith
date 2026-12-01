# Fine-tuned COCO retrieval · exported split · hard_negatives_text_aux_lr1e-4

Fine-tuning counterpart to the zero-shot baseline. The full EmbeddingGemma 2
backbone is frozen; three residual adapters are trained on cached 768-d
embeddings with a symmetric contrastive objective. See
`notebooks/01_fine_tune_retrieval_split.ipynb` for the executable workflow.

## Selected configuration

| field | value |
|---|---|
| configuration | `hard_negatives_text_aux_lr1e-4` |
| best epoch | 16 |
| trainable parameters | 4,728,580 |
| hidden width | 1024 |
| dropout / input dropout | 0.10 / 0.10 |
| hard negatives per row | 4 (from a top-32 pool) |
| text→text auxiliary weight | 0.10 |
| learning rate | 1e-04 |
| batch size | 512 |
| selection score (val) | 0.8119 |

## Test retrieval metrics

The test numbers below are produced once for this artifact, after validation-only model selection. The test rows and cache are identical to the previous 30,496-image run, so this comparison is split-matched.
The zero-shot column is the published `00_zero_shot_retrieval` baseline.

**Reading the metrics.** Image→Text has five relevant captions per image, so its R@1 is "any of five", not exact-caption accuracy; Text→Image is the strict single-positive direction; Text→Text uses four sibling captions and is an auxiliary diagnostic, not a standard COCO image–text benchmark. Raw R@k is not comparable across rows.

| direction | metric | zero-shot | fine-tuned | delta |
|---|---|---:|---:|---:|
| Image → Text | R@1 | 0.7044 | 0.7112 | +0.0068 |
| Image → Text | R@5 | 0.8852 | 0.8984 | +0.0132 |
| Image → Text | R@10 | 0.9372 | 0.9476 | +0.0104 |
| Image → Text | mAP@10 | 0.4997 | 0.5246 | +0.0250 |
| Text → Image | R@1 | 0.5765 | 0.5650 | -0.0114 |
| Text → Image | R@5 | 0.8028 | 0.8064 | +0.0035 |
| Text → Image | R@10 | 0.8706 | 0.8776 | +0.0070 |
| Text → Image | mAP@10 | 0.6728 | 0.6683 | -0.0045 |
| Text → Text | R@1 | 0.4284 | 0.4626 | +0.0342 |
| Text → Text | R@5 | 0.6538 | 0.6806 | +0.0268 |
| Text → Text | R@10 | 0.7434 | 0.7661 | +0.0227 |
| Text → Text | mAP@10 | 0.3058 | 0.3417 | +0.0358 |

Paired bootstrap over test queries (fine-tuned minus frozen, 2,000 resamples):

| direction | delta | 95% CI | P(improved) |
|---|---:|---:|---:|
| Image → Text R@1 | +0.0048 | [-0.0072, +0.0170] | 0.772 |
| Text → Image R@1 | -0.0118 | [-0.0165, -0.0070] | 0.000 |
| Text → Text R@1 | +0.0315 | [+0.0270, +0.0359] | 1.000 |

The table uses the published zero-shot baseline for continuity with the zero-shot deliverable. The bootstrap uses the frozen model recomputed on the same test cache (I2T R@1 0.7064, T2I R@1 0.5768, T2T R@1 0.4311), so its deltas are slightly smaller and are the like-for-like comparison.

Alignment on the fine-tuned test embeddings: paired image/caption cosine
0.6585 vs shuffled
0.0091; caption
query/document cosine 0.9358.

## Validation sweep

Epoch 0 is the frozen identity model and acts as a selection floor: a configuration that never beats zero-shot validation falls back to epoch 0 instead of reporting a regression as a gain.

| configuration | hidden | hard negatives | text aux | lr | best epoch | val I2T R@1 | val T2I R@1 | val score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hard_negatives_text_aux_lr1e-4 | 1024 | 4 | 0.10 | 1e-04 | 16 | 0.8740 | 0.7498 | 0.8119 |
| hard_negatives_text_aux | 1024 | 4 | 0.10 | 3e-05 | 16 | 0.8710 | 0.7520 | 0.8115 |
| hard_negatives | 1024 | 4 | 0.00 | 3e-05 | 16 | 0.8700 | 0.7516 | 0.8108 |
| in_batch | 1024 | 0 | 0.00 | 3e-05 | 30 | 0.8690 | 0.7458 | 0.8074 |
| hard_negatives_text_aux_compact | 64 | 4 | 0.10 | 3e-04 | 27 | 0.8650 | 0.7476 | 0.8063 |

## Data and leakage

* train 48,227 images / 241,135 captions from Karpathy train + restval (up to 1,000 per primary COCO category, seed 42)
* validation 1,000 images / 5,000 captions (first 1,000 Karpathy validation images)
* test 5,000 images / 25,000 captions (full Karpathy test; same rows and cache as the previous run)
* pairwise COCO id overlap: 0
* `val_1k` includes `COCO_val2014_000000460131.jpg`, a near-duplicate of test image `COCO_val2014_000000483545.jpg` (pixel correlation 0.993); the split is kept exactly as supplied
* test images or captions are never used for training or checkpoint selection

## Files

* `checkpoints/best_adapters.pt` — selected adapters + full training metadata
* `metrics/test_metrics.json`, `metrics/comparison.json`, `metrics/validation_sweep.json`
* `metrics/test_rankings.npz` — top-10 rankings for every test direction
* `figures/` — training curves, comparison bars, alignment histogram, qualitative panels
* `summary.json` — machine-readable record of the whole run

## Caveat

This is **adapter fine-tuning**, not full-backbone fine-tuning. With 8 GB of
VRAM, updating the 740M-parameter encoder is not practical for the full available
training split. The frozen-backbone design keeps the comparison honest: the only
difference from the zero-shot baseline is the trained retrieval adapters.
