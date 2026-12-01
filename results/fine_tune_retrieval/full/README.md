# Fine-tuned COCO retrieval · hard_negatives_text_aux

Fine-tuning counterpart to the zero-shot baseline. The full EmbeddingGemma 2
backbone is frozen; three residual adapters are trained on cached 768-d
embeddings with a symmetric contrastive objective. See
`notebooks/01_fine_tune_retrieval.ipynb` for the executable workflow.

## Selected configuration

| field | value |
|---|---|
| configuration | `hard_negatives_text_aux` |
| best epoch | 26 |
| trainable parameters | 4,728,580 |
| hidden width | 1024 |
| dropout / input dropout | 0.10 / 0.10 |
| hard negatives per row | 4 (from a top-32 pool) |
| text→text auxiliary weight | 0.10 |
| learning rate | 3e-05 |
| batch size | 512 |
| selection score (val) | 0.6521 |

## Test retrieval metrics

The test numbers below are produced once for this artifact, after validation-only model selection. The discarded high-learning-rate run is disclosed in the repository root `README.md`; it is not used here.
The zero-shot column is the published `00_zero_shot_retrieval` baseline.

**Reading the metrics.** Image→Text has five relevant captions per image, so its R@1 is "any of five", not exact-caption accuracy; Text→Image is the strict single-positive direction; Text→Text uses four sibling captions and is an auxiliary diagnostic, not a standard COCO image–text benchmark. Raw R@k is not comparable across rows.

| direction | metric | zero-shot | fine-tuned | delta |
|---|---|---:|---:|---:|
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

Paired bootstrap over test queries (fine-tuned minus frozen, 2,000 resamples):

| direction | delta | 95% CI | P(improved) |
|---|---:|---:|---:|
| Image → Text R@1 | +0.0158 | [+0.0036, +0.0276] | 0.993 |
| Text → Image R@1 | +0.0005 | [-0.0040, +0.0050] | 0.572 |
| Text → Text R@1 | +0.0373 | [+0.0331, +0.0416] | 1.000 |

The table above uses the published zero-shot baseline for continuity with the zero-shot deliverable. The bootstrap uses the frozen model recomputed on the same test cache (I2T R@1 0.7064, T2I R@1 0.5768, T2T R@1 0.4311), so its deltas are slightly smaller and are the like-for-like comparison.

Alignment on the fine-tuned test embeddings: paired image/caption cosine
0.6525 vs shuffled
0.0005; caption
query/document cosine 0.9471.

## Validation sweep

Epoch 0 is the frozen identity model and acts as a selection floor: a configuration that never beats zero-shot validation falls back to epoch 0 instead of reporting a regression as a gain.

| configuration | hidden | hard negatives | text aux | lr | best epoch | val I2T R@1 | val T2I R@1 | val score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hard_negatives_text_aux | 1024 | 4 | 0.10 | 3e-05 | 26 | 0.7275 | 0.5767 | 0.6521 |
| hard_negatives | 1024 | 4 | 0.00 | 3e-05 | 22 | 0.7255 | 0.5767 | 0.6511 |
| in_batch | 1024 | 0 | 0.00 | 3e-05 | 0 | 0.7103 | 0.5818 | 0.6460 |
| hard_negatives_text_aux_lr1e-4 | 1024 | 4 | 0.10 | 1e-04 | 0 | 0.7103 | 0.5818 | 0.6460 |
| hard_negatives_text_aux_compact | 64 | 4 | 0.10 | 3e-04 | 0 | 0.7103 | 0.5818 | 0.6460 |

## Data and leakage

* train 30,496 images / 152,480 captions
* the training split is the COCO val2014 remainder after the validation/test holdout and near-duplicate removal; it is not the full Karpathy train split
* validation 4,998 images / 24,990 captions
* test 5,000 images / 25,000 captions
* pairwise COCO id overlap: 0
* five captions per image; extra local annotations truncated
  (111 train,
  10 val,
  10 test rows)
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
