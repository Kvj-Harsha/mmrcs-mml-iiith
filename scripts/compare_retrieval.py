"""Zero-shot (notebook 01) vs fine-tuned epoch-2 (01_zero_shot_finetuned_epoch2_coco_nomic.ipynb): every retrieval direction.

Reads the cached embeddings both notebooks wrote (no model, no GPU), computes the metrics
behind 04_comparison_zero_shot_vs_finetuned.md, and draws its figures.

    uv run python scripts/compare_retrieval.py

Inputs:
    results/finetuned_1k_epoch2/embeddings.npz   01_zero_shot_finetuned_epoch2 notebook: fine-tuned image + shared text embeddings
    data/embeddings/images_ec2ca600fb3cadf0.npy  notebook 01: zero-shot image embeddings (cache entry)
    data/coco2014/annotations/instances_val2014.json  object categories of the test images
Outputs:
    figures/comparison_*.png, results/comparison/metrics.json
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
FT_NPZ = ROOT / "results/finetuned_1k_epoch2/embeddings.npz"
ZS_NPY = ROOT / "data/embeddings/images_ec2ca600fb3cadf0.npy"
ANN = ROOT / "data/coco2014/annotations/instances_val2014.json"
FIG = ROOT / "figures"
OUT = ROOT / "results/comparison"

# Chart tokens (validated: blue/orange pass every categorical check on the light surface).
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLORS = {"Zero-shot": "#2a78d6", "Fine-tuned (epoch 2)": "#eb6834"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


def load():
    d = np.load(FT_NPZ)
    text = torch.from_numpy(d["text_embeddings"])
    c2i = torch.from_numpy(d["caption_to_image"]).long()
    cocoids = d["cocoids"]
    images = {"Zero-shot": torch.from_numpy(np.load(ZS_NPY)),
              "Fine-tuned (epoch 2)": torch.from_numpy(d["image_embeddings"])}
    assert all(v.shape == (len(cocoids), 768) for v in images.values())
    return text, c2i, cocoids, images


def categories(cocoids):
    """Primary category (largest total area) and full category set for each test image."""
    ann = json.load(open(ANN))
    area, cats = {}, {}
    for a in ann["annotations"]:
        k = (a["image_id"], a["category_id"])
        area[k] = area.get(k, 0.0) + a["area"]
        cats.setdefault(a["image_id"], set()).add(a["category_id"])
    best = {}
    for (img, cat), ar in area.items():
        if img not in best or ar > best[img][1]:
            best[img] = (cat, ar)
    primary = np.array([best.get(int(c), (-1, 0))[0] for c in cocoids])
    sets = [cats.get(int(c), set()) for c in cocoids]
    return primary, sets


def cross_modal(sim, c2i, kmax=50):
    """Recall@1..kmax both directions, plus ground-truth ranks and hubness."""
    n_img = sim.shape[1]
    # Text -> Image
    t2i_rank = (sim > sim[torch.arange(len(c2i)), c2i].unsqueeze(1)).sum(1) + 1
    t2i_curve = [(t2i_rank <= k).float().mean().item() * 100 for k in range(1, kmax + 1)]
    # Image -> Text: rank of the best-placed correct caption
    top = sim.T.topk(kmax, 1).indices                       # [n_img, kmax]
    hit = c2i[top] == torch.arange(n_img).unsqueeze(1)
    i2t_curve = [hit[:, :k].any(1).float().mean().item() * 100 for k in range(1, kmax + 1)]
    best_correct = torch.stack([sim[c2i == i, i].max() for i in range(n_img)])
    i2t_rank = (sim.T > best_correct.unsqueeze(1)).sum(1) + 1
    # Hubness: how concentrated are the top-1 answers?
    top1_cap, top1_img = sim.argmax(0), sim.argmax(1)
    return {
        "t2i_curve": t2i_curve, "i2t_curve": i2t_curve,
        "t2i_median_rank": t2i_rank.median().item(), "t2i_mean_rank": t2i_rank.float().mean().item(),
        "i2t_median_rank": i2t_rank.median().item(), "i2t_mean_rank": i2t_rank.float().mean().item(),
        "i2t_distinct_top1_captions": int(top1_cap.unique().numel()),
        "i2t_max_images_per_top1_caption": int(top1_cap.bincount().max()),
        "t2i_distinct_top1_images": int(top1_img.unique().numel()),
        "t2i_max_captions_per_top1_image": int(top1_img.bincount().max()),
        "matched_pair_sim": sim[torch.arange(len(c2i)), c2i].mean().item(),
        "all_pair_sim": sim.mean().item(),
    }


def text_to_text(text, c2i, img, ks=(1, 5, 10)):
    """Sibling-caption recall (self excluded) and the strict variant's image-similarity lift."""
    s = text @ text.T
    s.fill_diagonal_(-float("inf"))
    top = s.topk(max(ks), 1).indices
    hit = c2i[top] == c2i.unsqueeze(1)
    rec = {f"R@{k}": hit[:, :k].any(1).float().mean().item() * 100 for k in ks}
    s[c2i.unsqueeze(1) == c2i.unsqueeze(0)] = -float("inf")   # drop all same-image captions
    nearest = s.argmax(1)
    lift_sim = (img[c2i] * img[c2i[nearest]]).sum(1)
    g = torch.Generator().manual_seed(42)
    rnd = torch.randint(0, len(c2i), (len(c2i),), generator=g)
    ok = c2i[rnd] != c2i
    rand_sim = (img[c2i[ok]] * img[c2i[rnd[ok]]]).sum(1)
    ii = img @ img.T
    off = ii[~torch.eye(len(img), dtype=torch.bool)]
    return rec, {"nearest_other": lift_sim.mean().item(), "random": rand_sim.mean().item(),
                 "lift": (lift_sim.mean() - rand_sim.mean()).item(),
                 "lift_in_sd": ((lift_sim.mean() - rand_sim.mean()) / off.std()).item()}


def image_to_image(img, primary, sets, ks=(1, 5, 10)):
    """Self-excluded neighbours: geometry, and COCO-category agreement as a proxy for relevance."""
    s = img @ img.T
    off = s[~torch.eye(len(img), dtype=torch.bool)]
    s.fill_diagonal_(-float("inf"))
    top = s.topk(max(ks), 1).indices.numpy()
    q = np.where(primary >= 0)[0]                 # queries with at least one annotated object
    same = primary[top[q]] == primary[q][:, None]
    out = {f"P@{k}": same[:, :k].mean() * 100 for k in ks}
    out["any_shared_P@1"] = np.mean([len(sets[i] & sets[top[i, 0]]) > 0 for i in q]) * 100
    cnt = np.bincount(primary[q])
    out["random_P"] = float(((cnt / cnt.sum()) ** 2).sum() * 100)
    top1 = s.max(1).values
    out.update({"top1_sim": top1.mean().item(), "unrelated_mean": off.mean().item(),
                "unrelated_sd": off.std().item(),
                "top1_z": ((top1.mean() - off.mean()) / off.std()).item(),
                "mean_embedding_norm": img.mean(0).norm().item(),
                "n_queries": int(len(q))})
    return out, off


def bars(ax, labels, series, ylabel, title, ylim=None):
    x = np.arange(len(labels))
    w = 0.36
    for j, (name, vals) in enumerate(series.items()):
        ax.bar(x + (j - 0.5) * w, vals, w * 0.94, color=COLORS[name], label=name,
               edgecolor=SURFACE, linewidth=2)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
    if ylim:
        ax.set_ylim(*ylim)


def main():
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    text, c2i, cocoids, images = load()
    primary, sets = categories(cocoids)
    names = list(images)

    M, offs = {}, {}
    for name, img in images.items():
        sim = text @ img.T
        cm = cross_modal(sim, c2i)
        t2t, lift = text_to_text(text, c2i, img)
        i2i, offs[name] = image_to_image(img, primary, sets)
        M[name] = {"cross_modal": cm, "t2t": t2t, "t2t_strict": lift, "i2i": i2i}
        print(f"{name}: t2i R@1 {cm['t2i_curve'][0]:.2f} | i2t R@1 {cm['i2t_curve'][0]:.2f} | "
              f"i2i P@1 {i2i['P@1']:.2f}")

    # ---- fig 1: Recall@1/5/10, both cross-modal directions
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key, title in [(axes[0], "t2i_curve", "Text → Image"), (axes[1], "i2t_curve", "Image → Text")]:
        bars(ax, ["R@1", "R@5", "R@10"],
             {n: [M[n]["cross_modal"][key][k - 1] for k in (1, 5, 10)] for n in names},
             "Recall (%)" if ax is axes[0] else "", title, ylim=(0, 100))
    axes[0].legend(loc="upper left")
    fig.suptitle("Cross-modal retrieval, COCO Karpathy test (5,000 images, 25,000 captions)",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "comparison_recall_bars.png", dpi=160)

    # ---- fig 2: Recall@K curves, K = 1..50
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    K = np.arange(1, 51)
    for ax, key, title in [(axes[0], "t2i_curve", "Text → Image"), (axes[1], "i2t_curve", "Image → Text")]:
        ends = {n: M[n]["cross_modal"][key][-1] for n in names}
        hi = max(ends, key=ends.get)
        for n in names:
            v = M[n]["cross_modal"][key]
            ax.plot(K, v, color=COLORS[n], linewidth=2, label=n)
            # End labels: nudge the higher one up and the lower one down so close values never collide.
            dy = 6 if n == hi else -6
            ax.annotate(f"{v[-1]:.1f}", (K[-1], v[-1]), xytext=(4, dy), textcoords="offset points",
                        va="center", fontsize=9, color=INK2)
        ax.set_xlabel("K")
        ax.set_title(title, loc="left")
        ax.set_xlim(1, 55)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Recall@K (%)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "comparison_recall_curves.png", dpi=160)

    # ---- fig 3: same-modality
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    bars(axes[0], ["R@1", "R@5", "R@10"], {n: [M[n]["t2t"][f"R@{k}"] for k in (1, 5, 10)] for n in names},
         "Recall (%)", "Text → Text (sibling caption, self excluded)", ylim=(0, 100))
    bars(axes[1], ["P@1", "P@5", "P@10"], {n: [M[n]["i2i"][f"P@{k}"] for k in (1, 5, 10)] for n in names},
         "Same main category (%)", "Image → Image (self excluded)", ylim=(0, 100))
    rp = M[names[0]]["i2i"]["random_P"]
    axes[1].axhline(rp, color=MUTED, linewidth=1, linestyle="--", label=f"random pick ({rp:.1f}%)")
    axes[0].legend(loc="upper left")
    axes[1].legend(loc="upper right", ncol=3, fontsize=8.5, handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "comparison_same_modality.png", dpi=160)

    # ---- fig 4: embedding geometry
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.linspace(-0.5, 1.0, 121)
    for n in names:
        o = offs[n].numpy()
        o = o[np.random.default_rng(0).choice(len(o), 400_000, replace=False)]
        axes[0].hist(o, bins=bins, histtype="step", linewidth=2, color=COLORS[n], density=True, label=n)
    axes[0].set_title("Image ↔ image cosine, unrelated pairs", loc="left")
    axes[0].set_xlabel("cosine similarity")
    axes[0].set_ylabel("density")
    axes[0].legend(loc="upper left")
    for n in names:
        sim = text @ images[n].T
        matched = sim[torch.arange(len(c2i)), c2i].numpy()
        rnd = sim[torch.arange(len(c2i)), torch.randint(0, sim.shape[1], (len(c2i),),
                  generator=torch.Generator().manual_seed(0))].numpy()
        b = np.linspace(-0.2, 0.7, 91)
        axes[1].hist(rnd, bins=b, histtype="step", linewidth=2, color=COLORS[n], density=True, linestyle=":")
        axes[1].hist(matched, bins=b, histtype="step", linewidth=2, color=COLORS[n], density=True)
    axes[1].set_title("Caption ↔ image cosine", loc="left")
    axes[1].set_xlabel("cosine similarity  (solid: matched pair · dotted: random pair)")
    fig.tight_layout()
    fig.savefig(FIG / "comparison_geometry.png", dpi=160)

    # ---- metrics
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not k.endswith("_curve")}
        return float(o) if isinstance(o, (np.floating, float)) else o
    out = {n: clean(M[n]) for n in names}
    for n in names:
        out[n]["cross_modal"]["recall"] = {
            f"{d}_R@{k}": M[n]["cross_modal"][f"{d}_curve"][k - 1] for d in ("t2i", "i2t") for k in (1, 5, 10, 50)}
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
