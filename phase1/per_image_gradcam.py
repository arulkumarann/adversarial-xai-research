"""Per-image Grad-CAM similarity (needed by the metric preview): SSIM and top-rho IoU (rho = 10/20/40 %) between the clean
and the attacked heat-map (target = original class), plus whether the label flipped and the perturbation L2.
    python phase1/per_image_gradcam.py --data /home/user/phase1_data_run3/phase1_run3 --out phase1/results_run3/per_image_gradcam.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from skimage.metrics import structural_similarity as ssim
from summarise import unpack

def iou(a, b, r):
    ma, mb = a >= np.quantile(a, 1 - r), b >= np.quantile(b, 1 - r)
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else 0.0

def task(args):
    ds, model, atk, root = args
    torch.set_num_threads(1)
    rows, k = [], 0
    for c in sorted((Path(root) / ds / model / "cheap").iterdir()):
        if not (c / f"{atk}.npz").exists(): continue
        zc, za = np.load(c / "clean.npz"), np.load(c / f"{atk}.npz")
        A, B = unpack(zc, "gradcam", "orig"), unpack(za, "gradcam", "orig")
        d = za["delta"].astype(np.float32).reshape(len(A), -1)
        for i in range(len(A)):
            rows.append(dict(dataset=ds, model=model, attack=atk, img=k, flipped=int(za["pred"][i] != za["y"][i]),
                             l2=float(np.linalg.norm(d[i])), ssim=float(ssim(A[i], B[i], data_range=1.0)),
                             iou10=iou(A[i], B[i], .1), iou20=iou(A[i], B[i], .2), iou40=iou(A[i], B[i], .4))); k += 1
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); root = Path(a.data); tasks = []
    for ds in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for m in sorted(ds.iterdir()):
            if (m / "cheap").exists():
                names = sorted({f.stem for c in (m / "cheap").iterdir() for f in c.glob("*.npz")} - {"clean"})
                tasks += [(ds.name, m.name, n, str(root)) for n in names]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(task, tasks, chunksize=2)):
            out += r
            if i % 20 == 0: print(i, "/", len(tasks), flush=True)
    pd.DataFrame(out).to_csv(a.out, index=False); print("done", len(out))
