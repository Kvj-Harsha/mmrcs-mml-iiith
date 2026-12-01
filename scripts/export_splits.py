"""Export the exact train / val / test image lists used by 02_finetune_coco_nomic_colab.ipynb.

Standalone and cross-platform (Windows / macOS / Linux): needs only `numpy` and `datasets`.
The COCO 2014 instance annotations (~240 MB zip) are downloaded into --coco-dir if missing.
The selection logic is copied from the notebook's sections 3-4 and must stay in sync with it.

    python export_splits.py --coco-dir data/coco2014 --out splits

Expected cocoid SHA-256 (",".join of cocoids in file order):
    train_1k_per_class  2915f427a40497de4a0f9417bd5d41e9df60e3907a5055f3a55e2a3f7b609628
    val_1k              7f7a454be36476cce70b43dc889eca6bd7ff038666d468d7dc355bf115c1f4a1
    test_5k             846d98a8a15391c14a85a522bf41d71bd94d6a34db1785f5dc7941e553b7d296
"""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from datasets import load_dataset

SEED = 42
IMAGES_PER_CLASS = 1000
N_VAL, N_TEST = 1000, 5000
CAPTIONS_PER_IMAGE = 5
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
ANN_FILES = ["annotations/instances_train2014.json", "annotations/instances_val2014.json"]
EXPECTED = {
    "train_1k_per_class": "2915f427a40497de4a0f9417bd5d41e9df60e3907a5055f3a55e2a3f7b609628",
    "val_1k": "7f7a454be36476cce70b43dc889eca6bd7ff038666d468d7dc355bf115c1f4a1",
    "test_5k": "846d98a8a15391c14a85a522bf41d71bd94d6a34db1785f5dc7941e553b7d296",
}


def ensure_annotations(coco_dir: Path):
    if all((coco_dir / f).exists() for f in ANN_FILES):
        return
    coco_dir.mkdir(parents=True, exist_ok=True)
    zpath = coco_dir / "annotations_trainval2014.zip"
    if not zpath.exists():
        print(f"downloading {ANN_URL} ...")
        part = zpath.with_suffix(".zip.part")
        with urllib.request.urlopen(ANN_URL) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        for name in ANN_FILES:
            z.extract(name, coco_dir)
    zpath.unlink()


def load_records(split, limit=None):
    ds = load_dataset("yerevann/coco-karpathy", split=split)
    out = []
    for row in ds:
        caps = [str(s).strip() for s in row["sentences"] if str(s).strip()]
        if len(caps) < CAPTIONS_PER_IMAGE:
            continue
        out.append({"cocoid": row["cocoid"], "filepath": row["filepath"], "filename": row["filename"],
                    "captions": caps[:CAPTIONS_PER_IMAGE]})
        if limit and len(out) >= limit:
            break
    return out


def primary_category(coco_dir: Path):
    """cocoid -> name of the category with the largest total annotated area in that image."""
    names, area = {}, {}
    for f in ANN_FILES:
        with open(coco_dir / f, encoding="utf-8") as fh:
            d = json.load(fh)
        names.update({c["id"]: c["name"] for c in d["categories"]})
        for a in d["annotations"]:
            k = (a["image_id"], a["category_id"])
            area[k] = area.get(k, 0.0) + a["area"]
        del d
    best = {}
    for (img, cat), ar in area.items():
        if img not in best or ar > best[img][1]:
            best[img] = (cat, ar)
    return {img: names[cat] for img, (cat, _) in best.items()}


def subsample(records, cls):
    rng = np.random.default_rng(SEED)
    groups = {}
    for i, r in enumerate(records):
        c = cls.get(r["cocoid"])
        if c is not None:
            groups.setdefault(c, []).append(i)
    keep = []
    for name in sorted(groups):
        keep += [int(i) for i in rng.permutation(groups[name])[:IMAGES_PER_CLASS]]
    return [{**records[i], "category": cls[records[i]["cocoid"]]} for i in sorted(keep)]


def write(out_dir: Path, name, records, note):
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["cocoid"] for r in records]
    digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    (out_dir / f"{name}.json").write_text(
        json.dumps({"note": note, "num_images": len(records), "cocoid_sha256": digest,
                    "images": records}, indent=1),
        encoding="utf-8")
    status = "OK" if digest == EXPECTED[name] else "MISMATCH"
    print(f"{name}: {len(records):,} images | sha256 {digest[:16]}... | {status}")
    return digest == EXPECTED[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco-dir", type=Path, default=Path("data/coco2014"),
                    help="where annotations/instances_{train,val}2014.json live (downloaded if missing)")
    ap.add_argument("--out", type=Path, default=Path("splits"))
    args = ap.parse_args()

    ensure_annotations(args.coco_dir)
    cls = primary_category(args.coco_dir)
    train = subsample(load_records("train") + load_records("restval"), cls)
    val = load_records("validation", N_VAL)
    test = load_records("test", N_TEST)

    ids = [{r["cocoid"] for r in s} for s in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]), "splits overlap"

    ok = [
        write(args.out, "train_1k_per_class", train,
              "Karpathy train+restval, up to 1,000 images per primary COCO category (largest total "
              "annotated area), numpy default_rng(42) permutation per category, categories in sorted "
              "order; images with no annotated objects excluded. First 5 Karpathy captions per image."),
        write(args.out, "val_1k", val, "First 1,000 images of the Karpathy validation split, in dataset order."),
        write(args.out, "test_5k", test, "The full Karpathy test split, 5,000 images, in dataset order."),
    ]
    if not all(ok):
        raise SystemExit("hash mismatch: the generated files differ from the published split")
    print("all three splits match the published SHA-256 values")


if __name__ == "__main__":
    main()
