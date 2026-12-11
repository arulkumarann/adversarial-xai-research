"""Phase 1 runner: every attack on every model, every explainer, everything recorded.

    python phase1/run_phase1.py select    --dataset imagenet --models densenet121 resnet50 ...   # common-correct image list
    python phase1/run_phase1.py cheap     --dataset imagenet --model resnet50 --n 250 --out /content/phase1_out
    python phase1/run_phase1.py expensive --dataset imagenet --model resnet50 --n 50  --out /content/phase1_out
    python phase1/run_phase1.py status    --out /content/phase1_out

Tiers
    cheap       Grad-CAM (last, mid), CAM, saliency, Integrated Gradients, LRP (where supported) for the clean image and
                for every attack, explaining both the ORIGINAL class and the class predicted on the adversarial image.
                Also stores the adversarial perturbation, logits and the attack trace (the curves).
    expensive   LIME (fresh and clean-superpixel variants), SHAP on a smaller image subset; re-uses the perturbations stored
                by the cheap tier, so the very same adversarial images are explained.

Every finished (chunk, attack) is its own shard; a rerun skips finished shards (resumable at any point).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from advxai import attacks2 as A2
from advxai import data2
from advxai import explain as E
from advxai import explain2 as E2
from advxai import record, zoo

SEED = 42
SWEEP_METHODS = ("gradcam", "cam")
CKPT_DIR = Path("checkpoints")


def get_model(name: str, dataset: str, random_weights: bool = False):
    if dataset == "imagenet":
        return zoo.load(name) if not random_weights else zoo._freeze(zoo.build(name, 1000, weights=None)).to(zoo.DEVICE)
    if dataset == "cifar10":
        return zoo.load(name, 10, checkpoint=str(CKPT_DIR / f"{name}_cifar10.pt"))
    if dataset == "fake":
        return zoo._freeze(zoo.build(name, 1000, weights=None)).to(zoo.DEVICE)
    raise ValueError(dataset)


def pack(v: np.ndarray):
    """Scale maps per image to max|v| = 1 and store as float16 plus the float32 scale (no precision loss for tiny values)."""
    flat = np.abs(v.reshape(len(v), -1)).max(1)
    scale = np.where(flat > 0, flat, 1.0).astype(np.float32)
    return (v / scale.reshape(-1, *([1] * (v.ndim - 1)))).astype(np.float16), scale


def put_heats(arrays, heats, tgt):
    for m, v in heats.items():
        a, s = pack(v)
        arrays[f"heat/{m}/{tgt}"], arrays[f"heatscale/{m}/{tgt}"] = a, s


def run_attack_safe(name, model, x, y, seed):
    """Run an attack on a batch; on CUDA OOM fall back to one image at a time."""
    try:
        return A2.run(name, model, x, y, seed)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        parts = [A2.run(name, model, x[i : i + 1], y[i : i + 1], seed + i) for i in range(len(x))]
        xa = torch.cat([p[0] for p in parts])
        T = max(p[1].shape[1] for p in parts)
        trace = torch.cat([torch.nn.functional.pad(p[1], (0, 0, 0, T - p[1].shape[1])) for p in parts])
        extra = {k: np.concatenate([np.atleast_1d(p[2][k]) for p in parts]) for k in parts[0][2]}
        return xa, trace, extra


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fail(out: Path, rec: dict):
    with open(out / "failures.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_select(a):
    ds = data2.get(a.dataset)
    models = {m: get_model(m, a.dataset, a.random_weights) for m in a.models}
    keep = data2.common_correct(ds, models, Path(a.selection or f"phase1/selection_{a.dataset}.json"), require_all=True)
    log(f"{a.dataset}: {len(keep)} images are correctly classified by all of {list(models)}")


def load_selection(a):
    p = Path(a.selection or f"phase1/selection_{a.dataset}.json")
    return json.loads(p.read_text())["names"]


def write_run_info(out: Path, a, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    info = record.run_info(dict(args=vars(a), attacks={k: dict(fn=v[0].__name__, **{kk: float(vv) if isinstance(vv, float) else vv for kk, vv in v[1].items()}) for k, v in A2.ALL_ATTACKS.items()},
                                explainers=dict(cheap=list(E2.CHEAP), expensive=list(E2.EXPENSIVE), lime_samples=300, lime_segments=50, shap_evals=400, ig_steps=32), **(extra or {})))
    with open(out / "run_info.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")


def cmd_cheap(a):
    out, rec = Path(a.out), record.Recorder(a.out)
    ds, model = data2.get(a.dataset), get_model(a.model, a.dataset, a.random_weights)
    names_all = load_selection(a)[: a.n]
    write_run_info(out, a)
    attacks = a.attacks or list(A2.ALL_ATTACKS)
    for chunk in range(math.ceil(len(names_all) / a.chunk)):
        names = names_all[chunk * a.chunk : (chunk + 1) * a.chunk]
        x = ds.load(names).to(zoo.DEVICE)
        y = torch.tensor([ds.label(n) for n in names], device=zoo.DEVICE)
        base = dict(images=names, seed=SEED * 1000 + chunk)
        if not rec.done(a.dataset, a.model, "cheap", chunk, "clean"):
            t0 = time.time()
            with torch.no_grad():
                logits = model(x)
            arrays = dict(x=(x * 255).round().byte().cpu().numpy(), logits=logits.cpu().numpy(), y=y.cpu().numpy())
            put_heats(arrays, E2.explain_cheap(model, x, y), "orig")
            rec.write(a.dataset, a.model, "cheap", chunk, "clean", arrays, dict(seconds=round(time.time() - t0, 2), **base))
        for atk in attacks:
            if rec.done(a.dataset, a.model, "cheap", chunk, atk):
                continue
            t0 = time.time()
            try:
                xa, trace, extra = run_attack_safe(atk, model, x, y, SEED * 1000 + chunk)
                with torch.no_grad():
                    out_logits = model(xa)
                pred = out_logits.argmax(1)
                arrays = dict(delta=(xa - x).half().cpu().numpy(), logits=out_logits.cpu().numpy(), trace=trace.numpy(), y=y.cpu().numpy(), pred=pred.cpu().numpy())
                methods = SWEEP_METHODS if atk in A2.SWEEPS else E2.CHEAP
                put_heats(arrays, E2.explain_cheap(model, xa, y, methods), "orig")
                put_heats(arrays, E2.explain_cheap(model, xa, pred, methods), "adv")
                arrays.update({f"extra/{k}": v for k, v in extra.items()})
                rec.write(a.dataset, a.model, "cheap", chunk, atk, arrays,
                          dict(seconds=round(time.time() - t0, 2), success=int((pred != y).sum()), n=len(names), **base))
                log(f"{a.dataset}/{a.model} chunk {chunk} {atk}: {int((pred != y).sum())}/{len(names)} fooled, {time.time()-t0:.1f}s")
            except Exception as e:  # keep going; the failure is recorded
                traceback.print_exc()
                fail(out, dict(dataset=a.dataset, model=a.model, tier="cheap", chunk=chunk, name=atk, error=repr(e)))
                torch.cuda.empty_cache()


def cmd_expensive(a):
    out, rec = Path(a.out), record.Recorder(a.out)
    ds, model = data2.get(a.dataset), get_model(a.model, a.dataset, a.random_weights)
    names_all = load_selection(a)[: a.n]
    write_run_info(out, a)
    attacks = a.attacks or list(A2.ATTACKS)
    for chunk in range(math.ceil(len(names_all) / a.chunk)):
        names = names_all[chunk * a.chunk : (chunk + 1) * a.chunk]
        x = ds.load(names).to(zoo.DEVICE)
        y = torch.tensor([ds.label(n) for n in names], device=zoo.DEVICE)
        segs = [E.clean_segments(x[i : i + 1]) for i in range(len(names))]
        base = dict(images=names)

        def explain(xs, tag):
            res = {"lime": [], "lime_fixed": [], "shap": []}
            for i in range(len(xs)):
                xi, ci = xs[i : i + 1], int(y[i])
                res["lime"].append(E.lime_map(model, xi, ci, seed=0))
                res["lime_fixed"].append(E.lime_map(model, xi, ci, seed=0, segments=segs[i]))
                res["shap"].append(E.shap_map(model, xi, ci))
                if tag == "clean":
                    res.setdefault("lime_rerun", []).append(E.lime_map(model, xi, ci, seed=1))
            arrays = {}
            for m, v in res.items():
                a_, s_ = pack(np.stack(v).astype(np.float32))
                arrays[f"heat/{m}/orig"], arrays[f"heatscale/{m}/orig"] = a_, s_
            return arrays

        if not rec.done(a.dataset, a.model, "expensive", chunk, "clean"):
            t0 = time.time()
            rec.write(a.dataset, a.model, "expensive", chunk, "clean", explain(x, "clean"), dict(seconds=round(time.time() - t0, 2), **base))
            log(f"{a.dataset}/{a.model} expensive chunk {chunk} clean {time.time()-t0:.1f}s")
        for atk in attacks:
            if rec.done(a.dataset, a.model, "expensive", chunk, atk):
                continue
            src = rec.path(a.dataset, a.model, "cheap", chunk, atk)
            if not src.exists():
                continue  # the cheap tier must finish this attack first
            t0 = time.time()
            try:
                delta = torch.from_numpy(np.load(src)["delta"].astype(np.float32)).to(zoo.DEVICE)
                if len(delta) != len(x):  # the expensive tier must use the same chunk size as the cheap tier it re-uses
                    raise ValueError(f"chunk size mismatch: cheap shard has {len(delta)} images, expensive chunk has {len(x)}; use the same --chunk")
                xa = (x + delta).clamp(0, 1)
                rec.write(a.dataset, a.model, "expensive", chunk, atk, explain(xa, atk), dict(seconds=round(time.time() - t0, 2), **base))
                log(f"{a.dataset}/{a.model} expensive chunk {chunk} {atk} {time.time()-t0:.1f}s")
            except Exception as e:
                traceback.print_exc()
                fail(out, dict(dataset=a.dataset, model=a.model, tier="expensive", chunk=chunk, name=atk, error=repr(e)))
                torch.cuda.empty_cache()


def cmd_status(a):
    done = record.Recorder(a.out).completed()
    from collections import Counter
    c = Counter((d, m, t) for d, m, t, _, _ in done)
    for k, v in sorted(c.items()):
        print(k, v, "shards")
    print("total shards:", len(done))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["select", "cheap", "expensive", "status"])
    p.add_argument("--dataset", default="imagenet", choices=["imagenet", "cifar10", "fake"])
    p.add_argument("--model", default="resnet50", choices=zoo.MODEL_NAMES)
    p.add_argument("--models", nargs="*", default=list(zoo.MODEL_NAMES))
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--chunk", type=int, default=10, help="images per shard; the expensive tier must use the same value as the cheap tier")
    p.add_argument("--attacks", nargs="*")
    p.add_argument("--out", default="phase1_out")
    p.add_argument("--selection")
    p.add_argument("--random-weights", action="store_true", help="smoke tests only")
    a = p.parse_args()
    torch.manual_seed(SEED)
    {"select": cmd_select, "cheap": cmd_cheap, "expensive": cmd_expensive, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
