"""Datasets for phase 1: an ImageNet sample (one validation-style image per class, 1000 images) and CIFAR-10 (test set,
upsampled to 224x224 so one pipeline serves every model).  `fake` gives random images for smoke tests only.

Selection: images are chosen so that EVERY model in the study classifies them correctly (the common-correct set), then
shuffled with a fixed seed and stored in selection_<dataset>.json; chunk k of size B is names[k*B:(k+1)*B]."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import data as D

SEED = 42
CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


class ImageNetSample:
    name, num_classes = "imagenet", 1000

    def __init__(self, root="data/imagenet_samples"):
        self.root = Path(root)
        if not any(self.root.glob("*.JPEG")):
            D.download_subset(1000, SEED, self.root)

    def all_names(self):
        return sorted(p.name for p in self.root.glob("*.JPEG"))

    def load(self, names):
        return torch.stack([D.load_image(self.root / n) for n in names])

    def label(self, name):
        return D.label_of(self.root / name, self.root)


class Cifar10Test:
    name, num_classes = "cifar10", 10

    def __init__(self, root="data/cifar10", per_class=100):
        import torchvision
        self.ds = torchvision.datasets.CIFAR10(root=root, train=False, download=True)
        rng = np.random.RandomState(SEED)
        targets = np.array(self.ds.targets)
        self.idx = []
        for c in range(10):
            self.idx += list(rng.choice(np.where(targets == c)[0], per_class, replace=False))

    def all_names(self):
        return [f"cifar10_test_{i:05d}" for i in self.idx]

    def load(self, names):
        """32x32 -> 224x224 bilinear (torch interpolate, the same op used in fine-tuning), rounded to the 1/255 grid."""
        import torch.nn.functional as F
        out = []
        for n in names:
            img = np.asarray(self.ds[int(n.split("_")[-1])][0].convert("RGB"))
            t = torch.from_numpy(img.copy()).permute(2, 0, 1).float()[None] / 255
            t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False).clamp(0, 1)
            out.append((t[0] * 255).round() / 255)
        return torch.stack(out)

    def label(self, name):
        return int(self.ds.targets[int(name.split("_")[-1])])


class Fake:
    """Random images and random labels: ONLY for smoke tests."""
    name, num_classes = "fake", 1000

    def __init__(self, n=12):
        self.n = n

    def all_names(self):
        return [f"fake_{i:03d}" for i in range(self.n)]

    def load(self, names):
        out = []
        for n in names:
            g = torch.Generator().manual_seed(int(n.split("_")[-1]))
            out.append(torch.rand(3, 224, 224, generator=g))
        return torch.stack(out)

    def label(self, name):
        return int(name.split("_")[-1]) % 1000


def get(name: str, **kw):
    return {"imagenet": ImageNetSample, "cifar10": Cifar10Test, "fake": Fake}[name](**kw)


@torch.no_grad()
def common_correct(dataset, models: dict, out_path: Path, batch=50, shuffle_seed=SEED, require_all=True) -> list[str]:
    """Names correctly classified by all `models` ({name: model}); shuffled; saved to out_path."""
    names = dataset.all_names()
    ok = np.ones(len(names), bool)
    for mname, model in models.items():
        dev = next(model.parameters()).device
        for i in range(0, len(names), batch):
            x = dataset.load(names[i : i + batch]).to(dev)
            pred = model(x).argmax(1).cpu().numpy()
            lab = np.array([dataset.label(n) for n in names[i : i + batch]])
            ok[i : i + batch] &= pred == lab
    keep = [n for n, k in zip(names, ok) if k]
    np.random.RandomState(shuffle_seed).shuffle(keep)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"dataset": dataset.name, "models": list(models), "n_candidates": len(names), "n_common_correct": len(keep), "names": keep}, indent=0))
    return keep
