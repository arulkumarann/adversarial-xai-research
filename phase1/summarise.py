"""Turn stored Phase 1 shards into small, git-friendly result tables (the big arrays stay in Hugging Face / on the Modal volume).

    python phase1/summarise.py --data /home/user/phase1_data_run3/phase1_run3 --out phase1/results_run3 --workers 4

Writes (all CSV/JSON, small)
  attack_summary.csv           per dataset/model/attack: images, success rate (label changed), norms, mean true-class probability / margin
  explanation_similarity.csv   cheap tier: per dataset/model/attack/method/target: mean + standard error of SSIM, Spearman, top-20% IoU
                               between the clean and the attacked heat-map (target 'orig' = explaining the original class,
                               'adv' = explaining the class predicted on the attacked image)
  expensive_similarity.csv     LIME (fresh and clean-superpixel variants) and SHAP: same metrics; plus the LIME self-similarity floor
  traces_mean.json             mean per-step attack trace (loss, margin, p_true, linf, l2)
Recipe (same as the first benchmark): maps are brought to 224x224 (CAM-type maps bilinearly upsampled), saliency uses |.|, IG / LRP use the
positive part, every map is min-max scaled; SSIM on the maps, Spearman rank correlation of all pixels, IoU of the top-20% pixels."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim

TOPK = 0.20


def unpack(z, method, tgt, signed_kind=None):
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


def stats(vals):
    v = np.array(vals)
    n = len(v)
    return dict(n=n, **{f"{k}": float(v[:, i].mean()) for i, k in enumerate(("ssim", "spearman", "iou_top20"))},
                **{f"{k}_sem": float(v[:, i].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0 for i, k in enumerate(("ssim", "spearman", "iou_top20"))})


def task_cheap(args):
    ds, model, atk, root = args
    torch.set_num_threads(1)
    cheap = Path(root) / ds / model / "cheap"
    chunks = [c for c in sorted(cheap.iterdir()) if (c / f"{atk}.npz").exists() and (c / "clean.npz").exists()]
    zs = [(np.load(c / "clean.npz"), np.load(c / f"{atk}.npz")) for c in chunks]
    y = np.concatenate([zc["y"] for zc, _ in zs]); pred = np.concatenate([za["pred"] for _, za in zs])
    lc = np.concatenate([zc["logits"] for zc, _ in zs]); la = np.concatenate([za["logits"] for _, za in zs])
    delta = np.concatenate([za["delta"].astype(np.float32) for _, za in zs]).reshape(len(y), -1)
    sm = lambda l: np.exp(l - l.max(1, keepdims=True)) / np.exp(l - l.max(1, keepdims=True)).sum(1, keepdims=True)
    ar = np.arange(len(y))
    mar = lambda l: l[ar, y] - np.where(np.eye(l.shape[1], dtype=bool)[y], -1e9, l).max(1)
    arow = dict(dataset=ds, model=model, attack=atk, n=len(y), success_rate=float((pred != y).mean()),
                linf=float(np.abs(delta).max(1).mean()), l2=float(np.linalg.norm(delta, axis=1).mean()), l0_frac=float((np.abs(delta) > 1e-8).mean()),
                clean_p_true=float(sm(lc)[ar, y].mean()), adv_p_true=float(sm(la)[ar, y].mean()), adv_margin=float(mar(la).mean()))
    tr = [za["trace"] for _, za in zs if za["trace"].shape[1] > 0]
    trace = None
    if tr:
        T = min(t.shape[1] for t in tr)
        trace = np.concatenate([t[:, :T] for t in tr]).mean(0).round(5).tolist()
    rows = []
    methods = [k.split("/")[1] for k in zs[0][1].files if k.startswith("heat/") and k.endswith("/orig")]
    for meth in methods:
        for tgt in ("orig", "adv"):
            vals = []
            for zc, za in zs:
                A, B = unpack(zc, meth, "orig"), unpack(za, meth, tgt)
                vals += [sim(A[i], B[i]) for i in range(len(A))]
            rows.append(dict(dataset=ds, model=model, attack=atk, method=meth, target=tgt, **stats(vals)))
    return arow, rows, (f"{ds}/{model}/{atk}", trace)


def task_expensive(args):
    ds, model, atk, root = args
    torch.set_num_threads(1)
    exp = Path(root) / ds / model / "expensive"
    chunks = [c for c in sorted(exp.iterdir()) if (c / "clean.npz").exists() and (atk == "clean" or (c / f"{atk}.npz").exists())]
    rows = []
    for meth in ("lime", "lime_fixed", "shap"):
        vals = []
        for c in chunks:
            zc = np.load(c / "clean.npz"); A = unpack(zc, meth, "orig")
            if atk == "clean":
                if meth != "lime":
                    continue
                B = unpack(zc, "lime_rerun", "orig")  # LIME self-similarity floor: same image, other random seed
            else:
                B = unpack(np.load(c / f"{atk}.npz"), meth, "orig")
            vals += [sim(A[i], B[i]) for i in range(len(A))]
        if vals:
            rows.append(dict(dataset=ds, model=model, attack="lime_floor" if atk == "clean" else atk, method=meth if atk != "clean" else "lime_vs_rerun", target="orig", **stats(vals)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="phase1/results_run3")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, etasks = [], []
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for m_dir in sorted(ds_dir.iterdir()):
            cheap = m_dir / "cheap"
            if cheap.exists():
                names = sorted({f.stem for c in cheap.iterdir() for f in c.glob("*.npz")} - {"clean"})
                tasks += [(ds_dir.name, m_dir.name, n, str(root)) for n in names]
            exp = m_dir / "expensive"
            if exp.exists():
                names = sorted({f.stem for c in exp.iterdir() for f in c.glob("*.npz")} - {"clean"}) + ["clean"]
                etasks += [(ds_dir.name, m_dir.name, n, str(root)) for n in names]
    print(len(tasks), "cheap tasks,", len(etasks), "expensive tasks", flush=True)
    arows, srows, traces = [], [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (arow, rows, (k, tr)) in enumerate(ex.map(task_cheap, tasks, chunksize=2)):
            arows.append(arow); srows += rows
            if tr: traces[k] = tr
            if i % 25 == 0: print("cheap", i, "/", len(tasks), flush=True)
        erows = [r for rows in ex.map(task_expensive, etasks, chunksize=2) for r in rows]
    pd.DataFrame(arows).to_csv(out / "attack_summary.csv", index=False)
    pd.DataFrame(srows).to_csv(out / "explanation_similarity.csv", index=False)
    pd.DataFrame(erows).to_csv(out / "expensive_similarity.csv", index=False)
    (out / "traces_mean.json").write_text(json.dumps(traces))
    print(len(arows), "attack rows;", len(srows), "similarity rows;", len(erows), "expensive rows ->", out, flush=True)


if __name__ == "__main__":
    main()
