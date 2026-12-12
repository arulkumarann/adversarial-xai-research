"""Phase 1 on Modal: the same benchmark code, run on serverless GPUs, unattended, with persistence built in.

Design (so that nothing can be lost):
  * every model runs in its OWN container and writes to its OWN folder on a persistent Modal Volume (/data/run3/<model>/),
  * a background thread in each container, every 5 minutes: (1) commits the Volume, (2) uploads new shards to the private
    Hugging Face dataset (checksum manifest), (3) writes a small heartbeat file; it does nothing when nothing changed,
  * stages are resumable: a finished shard is never recomputed, so a retry/restart continues where it stopped,
  * the pipeline is a deployed app: it keeps running with no client attached.

Setup (once):   pip install modal ; modal setup
                modal secret create hf-token HF_TOKEN=hf_xxx            (token with write access to the dataset repo)
Deploy / run:   modal deploy phase1/modal_app.py
                python -c "import modal; modal.Function.from_name('advxai-phase1','pipeline').spawn(passes=[50,100], expensive=[10,20])"
Smoke test:     python -c "import modal; print(modal.Function.from_name('advxai-phase1','smoke').remote())"
Budget guard:   MAX_GPU_HOURS below caps the total GPU time one pipeline call may use."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

try:  # needed at module level: FastAPI resolves the `request: Request` annotation of the web endpoint here
    from fastapi import Request
except ImportError:  # not needed on the laptop that only deploys
    Request = None

APP_NAME = "advxai-phase1"
HF_REPO = "arulkumarann/adversarial-xai-data"
RUN_NAME = "phase1_run3"
MODELS = ["resnet50", "densenet121", "efficientnet_b0", "vit_b_16", "vgg16"]
GPU = "T4"  # about $0.54/h; the work is partly CPU-bound, so a bigger GPU would not pay off
CPU, MEM = 4, 16384
MAX_GPU_HOURS = 14.0  # hard cap on summed GPU time for one pipeline call (about $12 at ~$0.85/h all-in)

REPO_ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "numpy", "scipy", "pandas", "scikit-image", "matplotlib", "lime", "shap",
                 "torchattacks", "zennit", "opencv-python-headless", "huggingface_hub", "tqdm", "pillow", "requests", "fastapi[standard]")
    .add_local_dir(str(REPO_ROOT / "advxai"), "/root/repo/advxai")
    .add_local_dir(str(REPO_ROOT / "phase1"), "/root/repo/phase1")
)
vol = modal.Volume.from_name("advxai-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token")          # HF_TOKEN=...
control_secret = modal.Secret.from_name("control-token")  # CONTROL_TOKEN=<any long random string>; lets the web endpoint below be called
app = modal.App(APP_NAME, image=image)


def _sh(cmd: str, cwd="/root/repo", check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if check and r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r.returncode


def _prepare():
    """Make the repo's relative paths (data/, checkpoints/) live on the persistent Volume."""
    for d in ("data", "checkpoints"):
        Path(f"/data/{d}").mkdir(parents=True, exist_ok=True)
        link = Path(f"/root/repo/{d}")
        if not link.exists():
            link.symlink_to(f"/data/{d}")
    Path("/data/run3").mkdir(parents=True, exist_ok=True)


@app.function(cpu=2, memory=4096, volumes={"/data": vol}, timeout=3600)
def prepare_data():
    """Download the ImageNet sample images and CIFAR-10 ONCE into the Volume (so parallel containers do not all download)."""
    _prepare()
    _sh("python -c \"from advxai import data; import pathlib; data.download_subset(1000, 42, pathlib.Path('data/imagenet_samples'))\"") if not any(Path("/data/data/imagenet_samples").glob("*.JPEG")) else print("imagenet samples already present")
    _sh("python -c \"import torchvision; torchvision.datasets.CIFAR10('data/cifar10', train=False, download=True); torchvision.datasets.CIFAR10('data/cifar10', train=True, download=True)\"")
    vol.commit()
    return {"imagenet_images": sum(1 for _ in Path("/data/data/imagenet_samples").glob("*.JPEG"))}


class _Saver(threading.Thread):
    """Every 5 minutes: commit the Volume, upload new shards to Hugging Face, write a heartbeat. Silent when nothing changed."""

    def __init__(self, model: str, interval: int = 300):
        super().__init__(daemon=True)
        self.model, self.interval, self.stop_flag, self.last_sig = model, interval, threading.Event(), None

    def once(self):
        root = Path(f"/data/run3/{self.model}")
        if not root.exists():
            return
        sig = sum(1 for _ in root.rglob("*.npz"))
        try:
            vol.commit()
        except Exception as e:  # noqa: BLE001
            print("VOLUME COMMIT FAILED", repr(e)[:200], flush=True)
        if sig != self.last_sig:
            r = subprocess.run([sys.executable, "phase1/tools/hf_upload.py", "incremental", "--data", str(root), "--dest", f"{RUN_NAME}"],
                               cwd="/root/repo", capture_output=True, text=True)
            msg = (r.stdout.strip().splitlines() or [""])[-1] if r.returncode == 0 else "HF UPLOAD FAILED: " + r.stderr[-200:]
            print(time.strftime("%T"), self.model, f"shards={sig}", msg, flush=True)
            (root / "heartbeat.json").write_text(json.dumps({"time": time.strftime("%F %T"), "shards": sig, "hf": msg}))
            self.last_sig = sig
            try:
                vol.commit()
            except Exception:  # noqa: BLE001
                pass

    def run(self):
        while not self.stop_flag.wait(self.interval):
            try:
                self.once()
            except Exception as e:  # noqa: BLE001
                print("SAVER ERROR", repr(e)[:200], flush=True)

    def finish(self):
        self.stop_flag.set()
        self.once()


def _run(cmd: str):
    _sh(f"{sys.executable} {cmd}")


@app.function(gpu=GPU, cpu=CPU, memory=MEM, volumes={"/data": vol}, secrets=[hf_secret], timeout=6 * 3600, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def stage_imagenet_and_finetune(model: str, n_imagenet: int, finetune: bool = True):
    """ImageNet cheap tier for one model, then (once) fine-tune it on CIFAR-10."""
    t0 = time.time(); _prepare(); vol.reload()
    saver = _Saver(model); saver.start()
    try:
        out = f"/data/run3/{model}"
        _run(f"phase1/run_phase1.py cheap --dataset imagenet --model {model} --n {n_imagenet} --out {out}")
        if finetune and not Path(f"/data/checkpoints/{model}_cifar10.pt").exists():
            _run(f"phase1/finetune_cifar.py --model {model} --epochs 2 --train-per-class 2000 --out /data/checkpoints --data /data/data/cifar10")
    finally:
        saver.finish()
    return {"model": model, "stage": "imagenet+finetune", "n": n_imagenet, "seconds": time.time() - t0}


@app.function(gpu=GPU, cpu=CPU, memory=MEM, volumes={"/data": vol}, secrets=[hf_secret], timeout=3 * 3600)
def select_cifar():
    """CIFAR-10 images that every model classifies correctly (needs all five fine-tuned checkpoints)."""
    _prepare(); vol.reload()
    _run(f"phase1/run_phase1.py select --dataset cifar10 --models {' '.join(MODELS)} --selection /data/selection_cifar10.json")
    vol.commit()
    return json.loads(Path("/data/selection_cifar10.json").read_text())["n_common_correct"]


@app.function(gpu=GPU, cpu=CPU, memory=MEM, volumes={"/data": vol}, secrets=[hf_secret], timeout=8 * 3600, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def stage_cifar_and_expensive(model: str, n_cifar: int, n_expensive: int):
    """CIFAR-10 cheap tier, then LIME/SHAP on a small ImageNet subset and a smaller CIFAR-10 subset."""
    t0 = time.time(); _prepare(); vol.reload()
    saver = _Saver(model); saver.start()
    try:
        out = f"/data/run3/{model}"
        _run(f"phase1/run_phase1.py cheap --dataset cifar10 --model {model} --n {n_cifar} --out {out} --selection /data/selection_cifar10.json")
        _run(f"phase1/run_phase1.py expensive --dataset imagenet --model {model} --n {n_expensive} --chunk 10 --out {out}")
        _run(f"phase1/run_phase1.py expensive --dataset cifar10 --model {model} --n {min(n_expensive, 10)} --chunk 10 --out {out} --selection /data/selection_cifar10.json")
    finally:
        saver.finish()
    return {"model": model, "stage": "cifar+expensive", "seconds": time.time() - t0}


@app.function(cpu=1, memory=2048, volumes={"/data": vol}, secrets=[hf_secret], timeout=24 * 3600)
def pipeline(passes: list[int] = (50, 100), expensive: list[int] = (10, 20), max_gpu_hours: float = MAX_GPU_HOURS):
    """Orchestrator (no GPU). Pass k: ImageNet cheap + CIFAR fine-tune -> CIFAR selection -> CIFAR cheap + LIME/SHAP, for all models in parallel.
    Budget guard: summed GPU time is tracked; a new stage is not started once max_gpu_hours is used up."""
    print("data:", prepare_data.remote(), flush=True)
    gpu_s = 0.0; log = []
    def room(label):
        left = max_gpu_hours - gpu_s / 3600
        print(f"[{label}] GPU hours used {gpu_s/3600:.2f} / {max_gpu_hours}", flush=True)
        return left > 0.5
    for n, ne in zip(passes, expensive):
        if not room(f"before pass N={n}"): log.append(f"stopped before N={n}: budget"); break
        res = list(stage_imagenet_and_finetune.starmap([(m, n, True) for m in MODELS])); gpu_s += sum(r["seconds"] for r in res)
        print("select cifar:", select_cifar.remote(), flush=True)
        if not room(f"before CIFAR/expensive N={n}"): log.append(f"stopped before CIFAR N={n}: budget"); break
        res = list(stage_cifar_and_expensive.starmap([(m, n, ne) for m in MODELS])); gpu_s += sum(r["seconds"] for r in res)
        log.append(f"pass N={n} done")
    return {"log": log, "gpu_hours": round(gpu_s / 3600, 2)}


@app.function(gpu=GPU, cpu=CPU, memory=MEM, volumes={"/data": vol}, secrets=[hf_secret], timeout=3600)
def smoke(model: str = "resnet50"):
    """Cheap end-to-end test (a few minutes, a few cents): one chunk of 10 ImageNet images, 4 attacks, then force an HF upload."""
    t0 = time.time(); prepare_data.remote(); vol.reload(); _prepare()
    out = f"/data/smoke/{model}"
    import torch
    info = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    _run(f"phase1/run_phase1.py cheap --dataset imagenet --model {model} --n 10 --chunk 10 --attacks noise_8 fgsm_8 pgd_8 patch_5 --out {out}")
    r = subprocess.run([sys.executable, "phase1/tools/hf_upload.py", "incremental", "--data", out, "--dest", "phase1_smoke"], cwd="/root/repo", capture_output=True, text=True)
    vol.commit()
    info.update(hf=(r.stdout.strip().splitlines() or [r.stderr[-200:]])[-1], seconds=round(time.time() - t0), shards=sum(1 for _ in Path(out).rglob("*.npz")))
    return info


@app.function(cpu=1, memory=4096, volumes={"/data": vol}, secrets=[hf_secret], timeout=3600)
def export_extras(include_checkpoints: bool = True):
    """Copy the provenance files and the CIFAR-10 checkpoints from the Volume to Hugging Face (phase1_run3/_meta/...).
    Needed because every model uploaded its manifest to the same path during the run, so only one survived."""
    from huggingface_hub import CommitOperationAdd, HfApi

    vol.reload()
    api, ops, listed, acc = HfApi(), [], [], {}
    for m in MODELS:
        root = Path(f"/data/run3/{m}")
        for name in ("manifest.jsonl", "failures.jsonl", "run_info.jsonl", "heartbeat.json", ".hf_uploaded.json"):
            p = root / name
            if p.exists():
                ops.append(CommitOperationAdd(path_in_repo=f"{RUN_NAME}/_meta/{m}/{name.lstrip('.')}", path_or_fileobj=str(p))); listed.append(f"{m}/{name}")
        j = Path(f"/data/checkpoints/{m}_cifar10.json")
        if j.exists():
            ops.append(CommitOperationAdd(path_in_repo=f"{RUN_NAME}/_meta/{m}/cifar10_finetune.json", path_or_fileobj=str(j)))
            acc[m] = json.loads(j.read_text())
    sel = Path("/data/selection_cifar10.json")
    if sel.exists():
        ops.append(CommitOperationAdd(path_in_repo=f"{RUN_NAME}/_meta/selection_cifar10.json", path_or_fileobj=str(sel))); listed.append("selection_cifar10.json")
    api.create_commit(repo_id=HF_REPO, repo_type="dataset", operations=ops, commit_message=f"{RUN_NAME}: provenance files ({len(ops)})")
    ck = []
    if include_checkpoints:
        for m in MODELS:
            p = Path(f"/data/checkpoints/{m}_cifar10.pt")
            if p.exists():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{RUN_NAME}/_meta/{m}/{m}_cifar10.pt", repo_id=HF_REPO, repo_type="dataset", commit_message=f"{m} CIFAR-10 checkpoint")
                ck.append(m)
    return {"provenance_files": listed, "cifar10_finetune": acc, "checkpoints_uploaded": ck}


# ---------------------------------------------------------------------------------------------------------------------
# Remote control over plain HTTPS (no Modal client needed): POST {"action": "smoke"|"start"|"status"|"stop", ...}
# with header  x-control-token: <CONTROL_TOKEN>.  Lets an agent behind a gRPC-less proxy start, watch and stop the run.
# ---------------------------------------------------------------------------------------------------------------------
state = modal.Dict.from_name("advxai-state", create_if_missing=True)


@app.function(secrets=[control_secret], volumes={"/data": vol}, cpu=0.5, memory=1024, timeout=120)
@modal.fastapi_endpoint(method="POST")
def control(body: dict, request: Request):
    import hmac

    from fastapi import HTTPException

    token = request.headers.get("x-control-token", "")
    if not hmac.compare_digest(token, os.environ.get("CONTROL_TOKEN", "unset-" + token + "x")):
        raise HTTPException(status_code=401, detail="bad token")
    action = body.get("action")
    calls = state.get("calls", {})
    if action == "smoke":
        c = smoke.spawn(body.get("model", "resnet50")); calls["smoke"] = c.object_id; state["calls"] = calls
        return {"started": "smoke", "call_id": c.object_id}
    if action == "start":
        c = pipeline.spawn(list(body.get("passes", [50, 100])), list(body.get("expensive", [10, 20])), float(body.get("max_gpu_hours", MAX_GPU_HOURS)))
        calls["pipeline"] = c.object_id; state["calls"] = calls; state["started_at"] = time.time()
        return {"started": "pipeline", "call_id": c.object_id}
    if action == "export":
        c = export_extras.spawn(bool(body.get("checkpoints", True))); calls["export"] = c.object_id; state["calls"] = calls
        return {"started": "export", "call_id": c.object_id}
    if action == "stop":
        stopped = []
        for name, cid in calls.items():
            try:
                modal.FunctionCall.from_id(cid).cancel(); stopped.append(name)
            except Exception as e:  # noqa: BLE001
                stopped.append(f"{name}: {e!r}"[:120])
        return {"cancelled": stopped}
    if action == "status":
        out = {"calls": {}, "models": {}, "started_at": state.get("started_at")}
        for name, cid in calls.items():
            try:
                out["calls"][name] = {"finished": True, "result": modal.FunctionCall.from_id(cid).get(timeout=0)}
            except TimeoutError:
                out["calls"][name] = {"finished": False}
            except Exception as e:  # noqa: BLE001
                out["calls"][name] = {"error": repr(e)[:200]}
        vol.reload()
        for m in MODELS:
            root = Path(f"/data/run3/{m}")
            hb = root / "heartbeat.json"
            out["models"][m] = {"shards_on_volume": sum(1 for _ in root.rglob("*.npz")) if root.exists() else 0, "heartbeat": json.loads(hb.read_text()) if hb.exists() else None}
        return out
    raise HTTPException(status_code=400, detail="unknown action")
