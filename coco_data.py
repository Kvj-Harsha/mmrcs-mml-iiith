"""COCO (image, caption) pairs for notebook 02.

Lives in a module, not the notebook, because macOS starts DataLoader workers with
`spawn`: each worker re-imports the dataset class by name, and a class defined in a
Jupyter cell cannot be found that way ("Can't get attribute 'CocoPairs' on __main__").
"""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class CocoPairs(Dataset):
    """One item per (image, caption) pair; each record contributes all its captions."""

    def __init__(self, records, img_size, mean, std, prefix=""):
        self.records = records
        self.img_size = img_size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.prefix = prefix
        self.pairs = [(i, c) for i, r in enumerate(records) for c in range(len(r["captions"]))]

    def __len__(self):
        return len(self.pairs)

    def image(self, i):
        im = Image.open(self.records[i]["path"])
        # Let libjpeg decode at a reduced scale (>= the target size) instead of decoding
        # the full ~640x480 frame and throwing most of it away in the resize.
        im.draft("RGB", (self.img_size, self.img_size))
        im = im.convert("RGB").resize((self.img_size, self.img_size), Image.BICUBIC)
        t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
        return (t - self.mean) / self.std

    def __getitem__(self, k):
        i, c = self.pairs[k]
        return {"px": self.image(i), "cap": self.prefix + self.records[i]["captions"][c]}


def collate(batch):
    return {"px": torch.stack([b["px"] for b in batch]),
            "caps": [b["cap"] for b in batch]}
