# COCO image–text retrieval with Nomic, and captioning with Florence-2

Image–text retrieval on COCO 2014 (Karpathy split) with `nomic-embed-vision-v1.5` + `nomic-embed-text-v1.5`:
zero-shot, full fine-tune, residual adapters and LoRA, each with single- and multi-positive training. Plus
COCO captioning with `microsoft/Florence-2-base`, zero-shot and fine-tuned.

## Setup

Python 3.12, managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                   # creates .venv from pyproject.toml + uv.lock
uv run python -m ipykernel install --user --name coco-zeroshot
uv run jupyter lab
```

The Colab / Kaggle notebooks install what they need in their first cell. Notebooks that push to the
Hugging Face Hub read `HF_TOKEN` from the environment (or Colab / Kaggle secrets); without it they run
locally and skip the upload.

## What is not in git

These are listed in `.gitignore` and are rebuilt by the notebooks or pulled from the Hub repos below:

| Path | Contents | Where to get it |
|---|---|---|
| `data/` | COCO 2014 images and annotations (~21 GB) | downloaded by the notebooks on first run |
| `checkpoints/` | training checkpoints (~1.1 GB each for the full fine-tune) | each notebook's Hugging Face repo |
| `results/` | metrics JSON, embeddings, eval charts | each notebook's Hugging Face repo, or re-run the notebook |
| `figures/` | `comparison_*.png` | `scripts/compare_retrieval.py` |
| `.venv/` | Python environment | `uv sync` |

`splits/` **is** committed: it holds the exact train / validation / test image lists and captions every
notebook uses, checked against the SHA-256 hashes under [Splits](#splits).

## Files

| File | What it does | Hugging Face repo |
|---|---|---|
| `01_nomic_zero_shot.ipynb` | Scores `nomic-embed-vision-v1.5` + `nomic-embed-text-v1.5` zero-shot on the test split: all four retrieval directions, pixel metrics, failure cases. | `srisidp/nomic-coco-zero-shot` |
| `02_nomic_full_finetune_multipositive_true.ipynb` | Fine-tunes the whole vision encoder (text encoder frozen) with `MULTI_POSITIVE = True`: each image trains against all 5 of its captions. Set `MULTI_POSITIVE = False` to get the single-positive run (`02_nomic_full_finetune`, not committed separately). Colab or Mac. | multi-positive: `srisidp/nomic-coco-finetune-colab-1k-multipos`; single-positive: `srisidp/nomic-coco-finetune-colab-1k` |
| `02_nomic_full_finetune_eval.ipynb` | Scores one saved checkpoint of the full fine-tune with `01`'s evaluation, on a Mac, without retraining (`CKPT_FILE`, `CKPT_REVISION`, `RUN_TAG`). | reads `srisidp/nomic-coco-finetune-colab-1k`, writes `srisidp/nomic-coco-finetune-eval` |
| `02_nomic_full_finetune_eval_multipositive_true.ipynb` | The same evaluation for the multi-positive full fine-tune's `best.pt`. `CKPT_REVISION` (default `main`) is resolved to a commit hash at load time. | reads `srisidp/nomic-coco-finetune-colab-1k-multipos`, writes `srisidp/nomic-coco-finetune-eval` |
| `03_nomic_adapter.ipynb` | Both encoders frozen; trains three residual adapters (image, caption-as-query, caption-as-candidate) on cached embeddings, with a 5-configuration validation sweep. Single-positive. Colab or Mac. | `srisidp/nomic-coco-adapter-1k` (also holds the cached embeddings) |
| `03_nomic_adapter_multipositive_true.ipynb` | The same notebook with `MULTI_POSITIVE = True`. | `srisidp/nomic-coco-adapter-1k-multipos` (embeddings read from `srisidp/nomic-coco-adapter-1k`) |
| `04_nomic_lora.ipynb` | Both encoders frozen; trains LoRA matrices inside every attention and MLP layer of both. Single-positive. Colab or Mac. | `srisidp/nomic-coco-lora-1k` |
| `04_nomic_lora_multipositive_true.ipynb` | The same notebook with `MULTI_POSITIVE = True`. | `srisidp/nomic-coco-lora-1k-multipos` |
| `05_florence2_zero_shot.ipynb` | Captions the test images with the pre-trained `microsoft/Florence-2-base` (not the COCO-fine-tuned `-ft`), `<CAPTION>` prompt, beam 3; scores BLEU-1–4, METEOR, ROUGE-L, CIDEr, SPICE. Colab or Mac. | `srisidp/florence2-base-coco-caption-zero-shot` |
| `06_florence2_finetune.ipynb` | Fine-tunes Florence-2-base's projection and language model (vision encoder frozen) to generate COCO captions; picks the epoch by validation CIDEr; same test scoring as `05`. Colab, Kaggle or Mac. | `srisidp/florence2-base-coco-caption-1k-v2` |
| `fine-tuning-florence-2-base.ipynb` | Executed copy (outputs kept) of an earlier `06_florence2_finetune`: early-stopping patience 2 instead of 5, and patience reset on any gain over `MIN_DELTA`. Kept as the record of that run. | — |
| `06_florence2_finetune_eval.ipynb` | Inference and evaluation only: loads `06`'s `best.pt` (`CKPT_REVISION` resolved to a commit hash, or `CKPT_LOCAL`), uses the beam `06` chose on validation for those weights (chooses it again if that record is missing), captions the test images and runs `06`'s test scoring; also captions any image path or URL. Needs only COCO val2014. Colab, Kaggle or Mac. | reads `srisidp/florence2-base-coco-caption-1k-v2`, writes `srisidp/florence2-base-coco-caption-eval` |
| `scripts/export_splits.py` | Writes the train / validation / test image lists to `splits/` and checks them against the shared SHA-256 hashes. | — |
| `scripts/compare_retrieval.py` | Zero-shot vs full fine-tune (epoch 2) metrics and figures: `results/comparison/metrics.json`, `figures/comparison_*.png`. | — |
| `coco_data.py` | Dataset class for the removed Mac fine-tuning notebook; not used by any current notebook. | — |

Every retrieval notebook (01–04) ends with the same evaluation cells and chart, saved as
`results/eval/<run>.json` and `results/eval/<run>_recall.png`. Both captioning notebooks (05, 06) end
with the same caption evaluation, saved as `results/eval_caption/<run>.json`, `<run>_metrics.png` and
`<run>_examples.png`. Each is pushed to that notebook's repo.

## Splits

COCO 2014, Karpathy split (`yerevann/coco-karpathy`), 5 captions per image.

| File | Train | Validation | Test |
|---|---|---|---|
| `01_nomic_zero_shot`, `05_florence2_zero_shot` | — | — | Karpathy `test`: 5,000 images, 25,000 captions |
| `02_nomic_full_finetune_eval` (and its `_multipositive_true` copy) | — | — | same 5,000 / 25,000 |
| `02_nomic_full_finetune`, `03_nomic_adapter`, `04_nomic_lora` (and their `_multipositive_true` copies), `06_florence2_finetune` | Karpathy `train` + `restval`, up to 1,000 images per main COCO category (seed 42): 48,227 images, 241,135 captions | Karpathy `validation`: all 5,000 images, 25,000 captions | same 5,000 / 25,000 |

Hashes of the image ids: train `2915f427…`, validation `a56fbf64…`, test `846d98a8…`.

## Hyperparameters

| | `02_nomic_full_finetune` | `03_nomic_adapter` | `04_nomic_lora` |
|---|---|---|---|
| Trained | vision encoder; text encoder frozen | 3 residual adapters on frozen embeddings | LoRA (rank 16, alpha 32) on `Wqkv`, `out_proj`, `fc11`, `fc12`, `fc2` in every block of both encoders |
| Trainable parameters | 93M | 4.7M (0.3M for `compact`) | 5.6M |
| Loss, single-positive | symmetric InfoNCE | symmetric InfoNCE (+ hard negatives, + text auxiliary, per configuration) | symmetric InfoNCE |
| Loss, `_multipositive_true` | Image → Text MIL-NCE over all 5 captions; Text → Image InfoNCE | same, and the text auxiliary term becomes MIL-NCE over sibling captions | Image → Text MIL-NCE over all 5 captions; Text → Image InfoNCE |
| Epochs | 3 (multi-positive: 15) | 20 | 20 |
| Steps per epoch | ~940: each image 5×, once per caption (multi-positive: 188, each image once with all 5) | 95: each image once | 188: each image once |
| Batch | 256 images; micro-batches of 128 with gradient caching on GPUs under 35 GB | 512 images | 256 images; micro-batches of 128 with gradient caching on GPUs under 35 GB |
| Captions per step | 256 (multi-positive: 1,280) | 512 (multi-positive: 2,560) | 256 (multi-positive: 1,280, text encoded in chunks of 512 with gradient caching) |
| Learning rate | 2e-5 | sweep: 3e-5 (`in_batch`, `hard_negatives`, `hard_negatives_text_aux`), 1e-4, 3e-4 (`compact`); temperature 1e-5 | 1e-4 |
| Optimizer | AdamW (0.9, 0.98), eps 1e-6, weight decay 0.01 | AdamW, weight decay 0.01 | AdamW (0.9, 0.98), eps 1e-6, weight decay 0.01 |
| Schedule | 10% warm-up, cosine decay | 10% warm-up, cosine decay | 10% warm-up, cosine decay |
| Gradient clip | 1.0 | 1.0 | 1.0 |
| Temperature | learnable, starts at 0.07, logit scale ≤ 100 | learnable, starting value fitted on training batches (logit scale 229.1 in the run so far) | learnable, starts at 0.07, logit scale ≤ 100 |
| Other | — | hidden 1024 (64 for `compact`), dropout 0.1, input dropout 0.1, 4 hard negatives sampled from the 32 nearest images, text auxiliary weight 0.1 | no LoRA dropout |
| Validation | every 500 steps and every epoch end | every epoch end; epoch 0 = frozen model | every epoch end |
| Selection | rsum (sum of the six Text → Image / Image → Text R@1/5/10) | mean of Image → Text and Text → Image R@1, over epochs and configurations | rsum |
| Early stopping | patience 3 validations, minimum gain 0.10 | patience 12 epochs | patience 3 epochs, minimum gain 0.10 |
| Checkpoints | every 500 steps + `best.pt` | each finished configuration + `best_adapters.pt` | every 100 steps, every epoch end + `best.pt` |
| Precision | fp16 + GradScaler on T4; bf16 on L4 / A100 / MPS | float32 | fp16 + GradScaler on T4; bf16 on L4 / A100 / MPS |
| Image size / caption length | 224 × 224 / 77 tokens | 224 × 224 / 77 tokens | 224 × 224 / 77 tokens |
| Seed | 42 | 2026 (split: 42) | 42 |

### Captioning: `06_florence2_finetune`

| | `06_florence2_finetune` |
|---|---|
| Model | `microsoft/Florence-2-base` @ `5ca5edf` (231M parameters), `<CAPTION>` prompt |
| Trained | image projection + language model (141M); vision encoder (90M) frozen |
| Loss | token cross-entropy on the caption, padding ignored |
| Epochs | 5; each epoch shows every training image once, with a caption it has not had yet, so 5 epochs use all 5 (1,507 steps) |
| Batch | 32 images; micro-batches of 16 on GPUs under 35 GB, 8 on MPS |
| Learning rate | 1e-5 |
| Optimizer | AdamW (0.9, 0.999), eps 1e-8, weight decay 0.05 (not on biases or norms) |
| Schedule | 10% warm-up, cosine decay |
| Gradient clip | 1.0 |
| Validation | every epoch end on all 5,000 validation images, greedy decoding, CIDEr with a Python tokenizer (within 0.3 of PTB); epoch 0 = pre-trained model (~130), training stops if it scores under 100 |
| Selection | validation CIDEr |
| Early stopping | patience 5 epochs without a gain of 0.5 CIDEr (so with 5 epochs it never stops early); `best.pt` is always the highest validation score, even when the gain is under 0.5 |
| Checkpoints | every 500 steps, every epoch end + `best.pt` |
| Precision | fp16 + GradScaler on T4; bf16 on L4 / A100 / MPS |
| Test decoding | beam 3 or 5, whichever scores higher validation CIDEr with the best weights; up to 40 new tokens |
| Seed | 42 |
