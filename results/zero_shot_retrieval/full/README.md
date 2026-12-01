# Zero-shot retrieval · COCO test

Model: `google/embeddinggemma-2`, 768-d, bfloat16, CUDA, no quantization.  
Split: Karpathy `test`, 5,000 images and 25,000 captions.

## Retrieval metrics

| Direction | Queries | Relevant/query | R@1 | R@5 | R@10 | mAP@10 |
|---|---:|---:|---:|---:|---:|---:|
| Image → Text | 5,000 | 5 | 0.7044 | 0.8852 | 0.9372 | 0.4997 |
| Text → Image | 25,000 | 1 | 0.5765 | 0.8028 | 0.8706 | 0.6728 |
| Text → Text | 25,000 | 4 | 0.4284 | 0.6538 | 0.7434 | 0.3058 |

Image/caption cosine alignment: **0.7440** paired vs **0.5689** shuffled.

## Image → Image quality

Full-reference, top 5 retrieved images per query, 5,000 queries:

| Rank | SSIM | PSNR (dB) |
|---|---:|---:|
| 1 | 0.1811 ± 0.1140 | 9.28 ± 1.83 |
| 2 | 0.1762 ± 0.1096 | 9.18 ± 1.80 |
| 3 | 0.1762 ± 0.1079 | 9.12 ± 1.77 |
| 4 | 0.1746 ± 0.1076 | 9.09 ± 1.76 |
| 5 | 0.1732 ± 0.1054 | 9.07 ± 1.76 |
| random baseline | 0.1515 ± 0.0780 | 8.53 ± 1.59 |

No-reference BRISQUE (lower is better; **not** combined with SSIM/PSNR):

| Group | BRISQUE |
|---|---:|
| rank 1 retrieved | 15.93 ± 11.79 |
| rank 2 retrieved | 16.01 ± 12.00 |
| rank 3 retrieved | 15.47 ± 11.34 |
| rank 4 retrieved | 15.80 ± 11.49 |
| rank 5 retrieved | 15.84 ± 11.62 |
| all images | 15.90 ± 11.70 |
| random baseline | 15.88 ± 11.68 |

## Files

- `summary.json` — configuration, fingerprints, metrics, quality summaries
- `metrics.json` — retrieval metrics
- `i2i_quality_summary.json` — full-reference and no-reference summaries
- `quality/i2i_quality_pairs.csv` — every retrieved pair with SSIM, PSNR and BRISQUE
- `quality/brisque_per_image.csv` — one BRISQUE score per image
- `figures/` — retrieval panels, metric chart, Image → Image quality chart
- `embeddings/`, `rankings/`, `quality/` — caches keyed by their full payloads
