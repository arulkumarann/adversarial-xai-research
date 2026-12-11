"""Turn stored Phase 1 shards into small, git-friendly result tables (the big arrays stay in the data folder / Drive).

    python phase1/summarise.py --data /home/user/phase1_data --out phase1/results

Writes
  attack_summary.csv         per dataset/model/attack: images, success rate (label changed), norms, mean final margin / confidence
  explanation_similarity.csv per dataset/model/attack/method/target: mean SSIM, Spearman, top-20% IoU between clean and attacked maps
  traces_mean.json           mean per-step trace (loss, margin, p_true, linf, l2) per dataset/model/attack
Similarity is computed on 224x224 maps: CAM-type maps are bilinearly upsampled; saliency uses |.|; IG / LRP use the positive part;
every map is min-max scaled. This is the same recipe as the first benchmark; Phase 2 studies other metrics."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim

TOPK = 0.20


def unpack(z, method, tgt):
    v = z[f"heat/{method}/{tgt}"].astype(np.float32) * z[f"heatscale/{method}/{tgt}"].reshape(-1, 1, 1)
    if method in ("ig", "lrp"):
        v = np.maximum(v, 0)
    elif method == "saliency":
        v = np.abs(v)
    if v.shape[-1] != 224:
        v = F.interpolate(torch.from_numpy(v)[:, None], size=(224, 224), mode="bilinear", align_corners=False)[:, 0].numpy()
    lo = v.reshape(len(v), -1).min(1)[:, None, None]
    hi = v.reshape(len(v), -1).max(1)[:, None, None]
    return (v - lo) / np.maximum(hi - lo, 1e-12)


def sim(a, b):
    s = float(ssim(a, b, data_range=1.0))
    rho = 0.0 if a.std() < 1e-9 or b.std() < 1e-9 else float(spearmanr(a.ravel(), b.ravel())[0])
    ma, mb = a >= np.quantile(a, 1 - TOPK), b >= np.quantile(b, 1 - TOPK)
    u = (ma | mb).sum()
    return s, rho, float((ma & mb).sum() / u) if u else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="phase1/results")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    attack_rows, sim_rows, traces = [], [], {}
    for ds_dir in sorted(p for p in data.iterdir() if p.is_dir()):
        for m_dir in sorted(ds_dir.iterdir()):
            cheap = m_dir / "cheap"
            if not cheap.exists():
                continue
            clean = {int(c.name): np.load(c / "clean.npz") for c in sorted(cheap.iterdir()) if (c / "clean.npz").exists()}
            names = sorted({f.stem for c in cheap.iterdir() for f in c.glob("*.npz")} - {"clean"})
            for atk in names:
                chunks = [c for c in sorted(cheap.iterdir()) if (c / f"{atk}.npz").exists() and int(c.name) in clean]
                if not chunks:
                    continue
                zs = [(clean[int(c.name)], np.load(c / f"{atk}.npz")) for c in chunks]
                y = np.concatenate([zc["y"] for zc, _ in zs]); pred = np.concatenate([za["pred"] for _, za in zs])
                logits_c = np.concatenate([zc["logits"] for zc, _ in zs]); logits_a = np.concatenate([za["logits"] for _, za in zs])
                delta = np.concatenate([za["delta"].astype(np.float32) for _, za in zs]).reshape(len(y), -1)
                sm = lambda l: np.exp(l - l.max(1, keepdims=True)) / np.exp(l - l.max(1, keepdims=True)).sum(1, keepdims=True)
                p_c, p_a = sm(logits_c)[np.arange(len(y)), y], sm(logits_a)[np.arange(len(y)), y]
                mar = lambda l: l[np.arange(len(y)), y] - np.where(np.eye(l.shape[1], dtype=bool)[y], -1e9, l).max(1)
                attack_rows.append(dict(dataset=ds_dir.name, model=m_dir.name, attack=atk, n=len(y), success_rate=float((pred != y).mean()),
                                        linf=float(np.abs(delta).max(1).mean()), l2=float(np.linalg.norm(delta, axis=1).mean()), l0_frac=float((np.abs(delta) > 1e-8).mean()),
                                        clean_p_true=float(p_c.mean()), adv_p_true=float(p_a.mean()), adv_margin=float(mar(logits_a).mean())))
                tr = [za["trace"] for _, za in zs if za["trace"].shape[1] > 0]
                if tr:
                    T = min(t.shape[1] for t in tr)
                    traces[f"{ds_dir.name}/{m_dir.name}/{atk}"] = np.concatenate([t[:, :T] for t in tr]).mean(0).round(5).tolist()
                methods = [k.split("/")[1] for k in zs[0][1].files if k.startswith("heat/") and k.endswith("/orig")]
                for meth in methods:
                    for tgt in ("orig", "adv"):
                        try:
                            vals = []
                            for zc, za in zs:
                                A, B = unpack(zc, meth, "orig"), unpack(za, meth, tgt)
                                vals += [sim(A[i], B[i]) for i in range(len(A))]
                            v = np.array(vals)
                            sim_rows.append(dict(dataset=ds_dir.name, model=m_dir.name, attack=atk, method=meth, target=tgt, n=len(v),
                                                 ssim=v[:, 0].mean(), spearman=v[:, 1].mean(), iou_top20=v[:, 2].mean()))
                        except KeyError:
                            pass
    pd.DataFrame(attack_rows).to_csv(out / "attack_summary.csv", index=False)
    pd.DataFrame(sim_rows).to_csv(out / "explanation_similarity.csv", index=False)
    (out / "traces_mean.json").write_text(json.dumps(traces))
    print(len(attack_rows), "attack rows;", len(sim_rows), "similarity rows ->", out)


if __name__ == "__main__":
    main()
