# Multimodal Media Retrieval and Captioning — Abhishek's Experiments (`abhishek` branch)

IIITH Capstone Project (CV-06) — [Problem Statement](problem-statement.md)

This branch contains all executed Kaggle notebooks, outputs, plots, and benchmark comparisons for **COCO 2017** exploratory data analysis, **CLIP ViT-B/32** Top-50 retrieval and fine-tuning, **CLIP RN50** 10K retrieval & multi-label evaluation, **BLIP** image captioning fine-tuning, and **SigLIP / Multi-Label Soft-SigLIP** loss ablations.

> **Note:** All notebooks are committed with their full executed outputs and inline plots so results render directly on GitHub.

---

## Repository Structure

### 1. [`eda/`](eda/) — COCO 2017 Exploratory Data Analysis & Manifests
| Notebook | What it does |
|---|---|
| [`eda/coco-2017-eda.ipynb`](eda/coco-2017-eda.ipynb) | Disjoint image-ID subset design (`20K` train / `2K` val / `8K` captioned held-out test / `8K` unlabeled official test demo), caption integrity & duplicate audit, vocabulary/Zipf analysis, image geometry & visual quality diagnostics |
| [`eda/latest-eda.ipynb`](eda/latest-eda.ipynb) | **Notebook 01 (Export-Ready Multi-Label EDA):** Full `train2017` (`118,287` images) & `val2017` (`5,000` images) 80-class multi-label analysis, co-occurrence & Jaccard matrices, 20%/60%/20% Head/Middle/Tail split, bounding-box size breakdown, and `Top-30` / `Top-40` / `Top-50` manifest exports |

### 2. [`clip/`](clip/) — CLIP ViT-B/32 Top-50 Retrieval Pipeline (`openai/clip-vit-base-patch32`)
| Notebook | What it does |
|---|---|
| [`clip/02_clip_vit_b32_baseline.ipynb`](clip/02_clip_vit_b32_baseline.ipynb) | **Notebook 02:** Zero-shot `openai/clip-vit-base-patch32` (`512-d`) retrieval baseline on Top-50 val (`4,520` images / `22,612` captions) across I→T, T→I, and shared-label I→I |
| [`clip/03_clip_similarity_threshold_analysis.ipynb`](clip/03_clip_similarity_threshold_analysis.ipynb) | **Notebook 03:** Cosine similarity threshold sweep (`0.05`–`0.50`, 71 steps) analyzing precision-recall-F1 trade-offs and positive vs negative score distributions |
| [`clip/04_clip_classwise_multilabel_eval.ipynb`](clip/04_clip_classwise_multilabel_eval.ipynb) | **Notebook 04:** Full `4,520 × 4,520` multi-label I→I evaluation (`1+` shared, `2+` shared, Jaccard ≥ `0.5`), Head/Middle/Tail class-wise breakdown, and frequent class-pair retrieval |
| [`clip/05_clip_vit_b32_2epoch_finetuning.ipynb`](clip/05_clip_vit_b32_2epoch_finetuning.ipynb) | **Notebook 05:** 2-epoch full fine-tuning of `openai/clip-vit-base-patch32` on Top-50 train (`107,518` images) with paired validation comparison |

### 3. [`clip-experiments/`](clip-experiments/) — CLIP RN50 10K Fine-Tuning & Deep Metric Suite (`RN50-quickgelu`)
| Notebook | What it does |
|---|---|
| [`clip-experiments/01_clip_rn50_finetuning.ipynb`](clip-experiments/01_clip_rn50_finetuning.ipynb) | 10-epoch InfoNCE fine-tuning of OpenAI `RN50-quickgelu` (`open_clip`, `1024-d`) on a disjoint 10K COCO 2017 split (`5,000` train / `2,000` val / `3,000` test), full I→T & T→I test metrics, and qualitative retrieval panels |
| [`clip-experiments/02_clip_rn50_multilabel_and_threshold_metrics.ipynb`](clip-experiments/02_clip_rn50_multilabel_and_threshold_metrics.ipynb) | Deep evaluation of the fine-tuned RN50 checkpoint vs zero-shot on the `3,000`-image test set: multi-label T2I/Jaccard NDCG, Head/Middle/Tail class-wise metrics, object-pair retrieval, global PR-AP/ROC-AUC, and threshold calibration |

### 4. [`blip/`](blip/) — BLIP Image Captioning (`Salesforce/blip-image-captioning-base`)
| Notebook | What it does |
|---|---|
| [`blip/blip_coco_captioning.ipynb`](blip/blip_coco_captioning.ipynb) | Pretrained vs 3-epoch fine-tuned BLIP (`224.0M` params) on the identical 10K COCO split (`5K / 2K / 3K`), evaluated with BLEU-1–4, METEOR, ROUGE-L, CIDEr, qualitative caption grids, and semantic alignment via fine-tuned CLIP RN50 |

### 5. [`siglip/`](siglip/) — SigLIP Loss & Multi-Label Soft-SigLIP Ablation
| Notebook | What it does |
|---|---|
| [`siglip/siglip_multilabel_ablation.ipynb`](siglip/siglip_multilabel_ablation.ipynb) | 5-way benchmark on the identical `3,000`-image test set comparing `Zero-Shot RN50`, `RN50 + InfoNCE`, `RN50 + Standard SigLIP`, `RN50 + Multi-Label Soft-SigLIP`, and pretrained `google/siglip-base-patch16-224` zero-shot |

*(Upstream base repository files from `main` — [`prepare_data.py`](prepare_data.py), [`prepare_cc.py`](prepare_cc.py), [`eda/eda.ipynb`](eda/eda.ipynb), [`eda/cc_eda.ipynb`](eda/cc_eda.ipynb), and [`clip-10k-task/`](clip-10k-task/) — are preserved intact on this branch.)*

---

## Summary of Results

### 1. EDA Findings ([`eda/`](eda/))

- **Full COCO 2017 Multi-Label Profile ([`eda/latest-eda.ipynb`](eda/latest-eda.ipynb)):**
  - `train2017`: `118,287` images (`860,001` box annotations across `80` classes); `78.69%` (`93,080`) are multi-label (mean `2.90` classes/image, max `18`).
  - `val2017`: `5,000` images (`36,781` annotations); `78.54%` (`3,927`) are multi-label (mean `2.93` classes/image, max `14`).
  - **20% / 60% / 20% Class Imbalance Split:** `16` Head classes (`person` = `64,115` train images down to `tv` = `4,561`), `48` Middle classes (`1,876`–`4,452`), `16` Tail classes (`189`–`1,734`).
  - **Object Scale (`896,780` valid boxes):** Small (`< 5%` image area) dominates with `616,358` train / `26,376` val boxes vs Medium (`144,047` / `6,158`) and Large (`99,594` / `4,247`).
  - **Top-50 Manifest (used by CLIP ViT-B/32 Notebooks 02–05):** Retains `107,518` train images (`90.90%`, `85.75%` multi-label) and `4,520` val images (`90.40%`, `85.97%` multi-label), preserving all original labels per image.
- **Image–Caption Integrity ([`eda/coco-2017-eda.ipynb`](eda/coco-2017-eda.ipynb)):**
  - `591,753` train captions (`mean 10.46` words, `median 10`, `max 49`), `44,042` lowercase whitespace tokens (`26,850` punctuation-normalized), `142` extra exact duplicate `(image_id, caption)` pairs (`0.024%`), and `0` missing captions/images in the exported disjoint `20K / 2K / 8K` splits.

---

### 2. CLIP ViT-B/32 Top-50 Pipeline (`4,520` Val Images / `22,612` Val Captions) ([`clip/`](clip/))

#### Pretrained Baseline vs 2-Epoch Fine-Tuning ([`02_clip_vit_b32_baseline.ipynb`](clip/02_clip_vit_b32_baseline.ipynb), [`05_clip_vit_b32_2epoch_finetuning.ipynb`](clip/05_clip_vit_b32_2epoch_finetuning.ipynb))
Fine-tuning setup: `openai/clip-vit-base-patch32` (`151.3M` params), `107,518` train images, `2` epochs, batch `32`, AdamW `lr=1e-5`, `wd=0.01`, AMP (loss `0.20916` → `0.18330`).

| Direction | Model | P@1 | P@5 | R@5 | HR@5 | R@10 | HR@10 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Image → Text** (`4,520` queries) | Pretrained ViT-B/32 | **50.62%** | **33.88%** | **33.87%** | **74.80%** | **44.85%** | **83.10%** | **0.6091** |
| **Image → Text** (`4,520` queries) | 2-Epoch Fine-Tuned | 43.69% | 30.84% | 30.83% | 69.12% | 42.83% | 79.12% | 0.5464 |
| **Text → Image** (`22,612` queries) | Pretrained ViT-B/32 | 30.90% | 11.00% | 55.02% | 55.02% | 66.10% | 66.10% | 0.4127 |
| **Text → Image** (`22,612` queries) | 2-Epoch Fine-Tuned | **31.39%** | **11.64%** | **58.22%** | **58.22%** | **70.25%** | **70.25%** | **0.4286** |

> **Key takeaway:** With batch `32` and `lr=1e-5` on `107.5K` images, 2-epoch fine-tuning improved T→I (`+4.15%` R@10, `+0.0160` MRR) but regressed I→T (`-6.92%` R@1, `-0.0627` MRR) — motivating the cosine-warmup, higher batch size (`128`), and `RN50-quickgelu` recipe in [`clip-experiments/`](clip-experiments/).

#### Similarity Threshold Study & Multi-Label I→I Evaluation ([`03_clip_similarity_threshold_analysis.ipynb`](clip/03_clip_similarity_threshold_analysis.ipynb), [`04_clip_classwise_multilabel_eval.ipynb`](clip/04_clip_classwise_multilabel_eval.ipynb))
- **Threshold Sweep (`0.05`–`0.50`):** Optimal micro-F1 occurs at **`0.33`** (`F1 = 0.1900`, Precision `17.67%`, Recall `20.54%`, `5.81` captions/image). A lower cutoff like `0.27` lifts Recall to `84.74%` but collapses Precision to `2.30%` (`184.3` captions/image). Sampled positive median cosine similarity is `0.3052` vs negative median `0.1497`.
- **Multi-Label I→I (`4,520 × 4,520`):**
  - `≥1` shared class: P@1 `94.16%`, P@5 `92.34%`, HR@5 `99.31%`, NDCG@10 `91.67%`
  - `≥2` shared classes: P@1 `54.91%`, P@5 `51.30%`, HR@5 `74.71%`, NDCG@10 `50.06%`
  - `Jaccard ≥ 0.50`: P@1 `49.07%`, P@5 `44.98%`, HR@5 `75.62%`, NDCG@10 `43.87%`
  - Head / Middle / Tail P@10: `37.80%` / `53.77%` / `27.16%` (HR@10: `84.96%` / `88.18%` / `71.88%`).

---

### 3. CLIP RN50 10K Fine-Tuning & Deep Evaluation ([`clip-experiments/`](clip-experiments/))

Split (`split.json`, seed `42`): **5,000 train** (`train2017`) · **2,000 val** (`val2017`) · **3,000 test** (`train2017`, disjoint, `15,000` captions).
Recipe (`01_clip_rn50_finetuning.ipynb`): `open_clip` `RN50-quickgelu` (`1024-d`), `10` epochs, batch `128`, AdamW `lr=1e-5`, `wd=0.5`, cosine LR with `50`-step warmup, best validation Mean Recall checkpoint (`76.03%` at epoch 9 vs `69.92%` zero-shot).

#### Standard Retrieval on Test Set (`3,000` images / `15,000` captions)
| Metric | Zero-Shot RN50 | Fine-Tuned RN50 | Gain |
|---|---:|---:|---:|
| **I→T R@1 / R@5 / R@10** | 57.53 / 80.30 / 87.73 | **61.43 / 84.33 / 91.00** | +3.90 / +4.03 / +3.27 |
| **I→T MRR / mAP** | 67.87 / 42.41 | **71.29 / 48.74** | +3.43 / +6.32 |
| **T→I R@1 / R@5 / R@10** | 35.00 / 61.28 / 72.77 | **42.09 / 70.87 / 81.67** | +7.09 / +9.59 / +8.90 |
| **T→I MRR (= mAP) / NDCG@10** | 47.46 / 52.58 | **55.27 / 60.92** | +7.81 / +8.34 |
| **Mean Recall (avg of 6)** | 65.77% | **71.90%** | **+6.13** |

#### Multi-Label, Pairwise & Threshold Calibration ([`02_clip_rn50_multilabel_and_threshold_metrics.ipynb`](clip-experiments/02_clip_rn50_multilabel_and_threshold_metrics.ipynb))
- **Multi-Label T2I (`3,000` test images, avg `2.91` labels/img):**
  - `2+` shared classes (all 80): P@1 `76.36% → 82.32%` (`+5.95`), NDCG@5 `66.03% → 70.96%` (`+4.93`)
  - `2+` shared classes (excluding `person`): P@1 `61.78% → 66.94%` (`+5.17`), HR@5 `88.19% → 91.63%` (`+3.44`)
  - Continuous Mean Jaccard@1: `68.63% → 73.17%` (`+4.54`); Graded Jaccard NDCG@5: `63.20% → 66.47%` (`+3.28`)
- **Object-Pair Retrieval (Macro-Avg):** All pairs P@1 `49.49% → 58.79%` (`+9.30`), HR@5 `83.29% → 88.61%` (`+5.32`); Non-person pairs P@1 `48.99% → 57.49%`, HR@5 `84.32% → 89.04%`.
- **Head / Middle / Tail P@10:** Head `43.48% → 45.84%`, Middle `62.02% → 63.15%`, Tail `51.91% → 50.03%` (`-1.88`, showing mild tail forgetting under standard InfoNCE).
- **Cosine Separation & Threshold Calibration (Test):** Mean Pos-Neg gap widens `0.1503 → 0.1952` (Cohen's *d* `4.06 → 4.74`), Global PR-AP doubles `16.49% → 33.13%`, ROC-AUC reaches `99.79%`. Re-calibrating the threshold on val (`0.27 → 0.24`) boosts Test F1 from `22.69% → 35.78%` (`+13.09`).

---

### 4. BLIP Image Captioning (`Salesforce/blip-image-captioning-base`) ([`blip/`](blip/))

Trained on the exact same `split.json` (`5,000` train / `2,000` val / `3,000` test) for `3` epochs (`bs=8`, `grad_accum=4`, `lr=1e-5`, `wd=0.05`, cosine warmup `10%`, beam search `num_beams=3`).

| Split | Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Val** (`2K`) | Pretrained BLIP | 69.74 | 56.31 | 44.17 | 34.27 | 47.88 | 53.93 | 112.08 |
| **Val** (`2K`) | Fine-Tuned BLIP | **77.21** | **61.94** | **48.36** | **37.51** | **56.08** | **58.56** | **131.55** |
| **Test** (`3K`) | Pretrained BLIP | 69.57 | 56.55 | 44.79 | 35.11 | 47.93 | 53.87 | 110.71 |
| **Test** (`3K`) | Fine-Tuned BLIP | **78.53** | **63.89** | **50.77** | **40.05** | **57.93** | **60.16** | **135.81** |
| **Test Gain** | | **+8.95** | **+7.34** | **+5.97** | **+4.93** | **+10.00** | **+6.30** | **+25.11** |

- **Cross-Model Semantic Alignment (Mean Fine-Tuned CLIP RN50 Cosine Sim on `3K` Test):** Pretrained BLIP `0.2281` → Human GT (ref #1) `0.2365` → **Fine-Tuned BLIP `0.2403`**.

---

### 5. SigLIP & Multi-Label Soft-SigLIP 5-Way Ablation ([`siglip/`](siglip/))

Evaluated on the identical `3,000`-image test split (`10` epochs, `bs=128`, backbone `lr=1e-5`, SigLIP head `lr=5e-3`). `ML Soft-SigLIP` assigns soft targets (`soft_alpha=0.25`, `fn_damp=0.5`) to off-diagonal image-caption pairs sharing `≥2` COCO classes and non-person Jaccard `≥ 0.50`.

| Metric (Test Set, %) | Zero-Shot RN50 | RN50 + InfoNCE | RN50 + Std SigLIP | RN50 + ML Soft-SigLIP | Pretrained SigLIP-B/16 (ZS) |
|---|---:|---:|---:|---:|---:|
| **I→T R@1 / R@5 / R@10** | 57.53 / 80.30 / 87.73 | **61.43 / 84.33 / 91.00** | 60.07 / 83.70 / 90.10 | 59.37 / 83.77 / 90.30 | **72.33 / 90.67 / 95.07** |
| **T→I R@1 / R@5 / R@10** | 35.00 / 61.28 / 72.77 | 42.09 / 70.87 / 81.67 | **42.65 / 71.85 / 82.01** | 41.90 / 70.91 / 81.68 | **53.73 / 78.64 / 86.33** |
| **Mean Recall** | 65.77 | **71.90** | 71.73 | 71.32 | **79.46** |
| **I→T MRR / T→I MRR** | 67.87 / 47.46 | **71.29** / 55.27 | 70.50 / **55.77** | 70.32 / 55.10 | **80.32 / 65.00** |
| **ML 2+ all P@1 / NDCG@5** | 76.36 / 66.03 | 82.32 / 70.96 | 81.95 / 70.47 | **82.94 / 72.81** | **87.53 / 75.65** |
| **ML 2+ no-pers P@1 / NDCG@5** | 61.78 / 49.17 | 66.94 / 52.20 | 68.11 / 53.04 | **68.48 / 53.82** | **75.87 / 57.80** |
| **Mean Jaccard@1 / Graded NDCG@5** | 68.63 / 63.20 | 73.17 / 66.47 | 73.48 / 66.56 | **73.75 / 67.67** | **79.25 / 69.59** |
| **Head / Middle / Tail P@10** | 43.48 / 62.02 / 51.91 | 45.84 / 63.15 / 50.03 | 46.31 / 63.39 / 49.29 | **47.29 / 65.71 / 51.95** | **48.34** / 65.43 / **54.65** |
| **Tail F1@10** | 20.67 | 19.89 | 19.63 | **20.69** | **22.07** |
| **Object-Pair P@1 / HR@5** | 49.49 / 83.29 | 58.79 / 88.61 | **60.30 / 89.29** | 59.76 / 88.89 | **65.99 / 92.49** |
| **Test F1@τ\* / Global PR-AP** | 22.69 / 16.49 | 35.78 / **33.13** | **36.67** / 33.09 | 34.12 / 31.15 | **40.02 / 37.98** |
| **Cohen's *d* / Pos-Neg Gap** | 4.06 / 0.15 | 4.74 / 0.20 | 5.08 / **0.32** | **5.12 / 0.32** | 4.61 / 0.19 |

- **Key Insights:**
  - Among RN50 fine-tuned models, **Standard SigLIP** achieves the highest T→I R@1 (`42.65%`), T→I MRR (`55.77%`), Object-Pair P@1 (`60.30%`), and Test F1@τ* (`36.67%`), while expanding the Pos-Neg similarity gap from `0.15` to `0.32`.
  - **ML Soft-SigLIP** solves the rare-class degradation of InfoNCE/Standard SigLIP (lifting Tail P@10 from `50.03%`/`49.29%` up to **`51.95%`**, Tail F1@10 **`20.69%`**) and tops all RN50 runs on multi-label Jaccard & NDCG@5 metrics (`73.75%` Mean Jaccard@1, `72.81%` ML 2+ NDCG@5).
  - Pretrained **`google/siglip-base-patch16-224`** zero-shot sets a strong ViT-B/16 upper reference (`79.46%` Mean Recall, `37.98%` PR-AP).
