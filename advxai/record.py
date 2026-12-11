"""Shard recording: atomic writes, SHA-256 checksums and an append-only manifest, so nothing is ever silently lost.

Layout:  <root>/<dataset>/<model>/<tier>/<chunk:04d>/<name>.npz     name = clean | <attack name>
         <root>/manifest.jsonl   one JSON line per finished shard (path, sha256, bytes, images, seconds, ...)
         <root>/run_info.json    library versions, hardware, git commit, attack/explainer settings
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Recorder:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "manifest.jsonl"

    def path(self, dataset, model, tier, chunk, name) -> Path:
        return self.root / dataset / model / tier / f"{chunk:04d}" / f"{name}.npz"

    def done(self, dataset, model, tier, chunk, name) -> bool:
        return self.path(dataset, model, tier, chunk, name).exists()

    def write(self, dataset, model, tier, chunk, name, arrays: dict, meta: dict) -> Path:
        p = self.path(dataset, model, tier, chunk, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, p)
        rec = dict(dataset=dataset, model=model, tier=tier, chunk=chunk, name=name, path=str(p.relative_to(self.root)),
                   sha256=sha256_file(p), bytes=p.stat().st_size, keys=sorted(arrays), written=time.strftime("%F %T"), **meta)
        with open(self.manifest, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return p

    def completed(self) -> set[tuple]:
        done = set()
        if self.manifest.exists():
            for l in self.manifest.read_text().splitlines():
                r = json.loads(l)
                done.add((r["dataset"], r["model"], r["tier"], r["chunk"], r["name"]))
        return done


def run_info(extra: dict) -> dict:
    import torch, torchvision
    info = dict(time=time.strftime("%F %T"), python=platform.python_version(), platform=platform.platform(),
                torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    for lib in ("torchattacks", "lime", "shap", "zennit", "numpy", "scipy", "skimage"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            info[lib] = None
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        info["git_commit"] = None
    info.update(extra)
    return info
