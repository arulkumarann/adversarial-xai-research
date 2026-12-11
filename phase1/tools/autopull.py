"""Watch a running Phase 1 job on Colab and pull each finished (stage, model) into a local data folder, verifying checksums.

    python phase1/tools/autopull.py --session p1 --local /home/user/phase1_data --colab colab --until DONE_B_vgg16

Markers written by phase1/overnight.sh:  DONE_<stage>_<model>   (stage A, A2, A3 = ImageNet cheap, C, C2 = CIFAR-10 cheap, B = ImageNet expensive).
Also pulls the small bookkeeping files (logs, selection_cifar10.json, CIFAR-10 checkpoint accuracies, failures, run info)."""
import argparse, json, subprocess, time
from pathlib import Path

SUBDIR = {"A": ("imagenet", "cheap"), "A2": ("imagenet", "cheap"), "A3": ("imagenet", "cheap"), "C": ("cifar10", "cheap"), "C2": ("cifar10", "cheap"), "C3": ("cifar10", "cheap"), "B": ("imagenet", "expensive"), "B2": ("imagenet", "expensive"), "BC": ("cifar10", "expensive")}

def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True); ap.add_argument("--local", required=True); ap.add_argument("--colab", default="colab")
    ap.add_argument("--until", default="DONE_ALL"); ap.add_argument("--interval", type=int, default=240)
    ap.add_argument("--remote-out", default="/content/phase1_out"); ap.add_argument("--puller", default="phase1/tools/pull_from_colab.py")
    a = ap.parse_args()
    local = Path(a.local); local.mkdir(parents=True, exist_ok=True)
    state_f = local / ".pulled.json"; pulled = json.loads(state_f.read_text()) if state_f.exists() else {}
    probe = Path("/tmp/_probe.py")
    probe.write_text(f"import os,json;print(json.dumps(sorted(f for f in os.listdir('{a.remote_out}') if f.startswith('DONE_'))))")
    side = Path("/tmp/_side.py")
    side.write_text("import subprocess,os;os.chdir('/content');subprocess.run('mkdir -p /content/side && cp /content/logs/*.log /content/side/ 2>/dev/null; cp /content/adv/phase1/selection_cifar10.json /content/side/ 2>/dev/null; cp /content/adv/checkpoints/*.json /content/side/ 2>/dev/null; cp /content/phase1_out/failures.jsonl /content/phase1_out/run_info.jsonl /content/phase1_out/manifest.jsonl /content/side/ 2>/dev/null; tar -cf /content/side.tar -C /content side',shell=True);print('ok')")
    while True:
        r = run([a.colab, "exec", "-s", a.session, "-f", str(probe)])
        try:
            markers = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            print(time.strftime("%T"), "probe failed:", r.stdout[-200:], r.stderr[-200:], flush=True); time.sleep(a.interval); continue
        for mk in markers:
            if mk in pulled or mk in ("DONE_ALL",): continue
            parts = mk[len("DONE_"):].split("_", 1)
            if len(parts) != 2 or parts[0] not in SUBDIR: continue
            stage, model = parts; ds, tier = SUBDIR[stage]
            p = run(["python3", a.puller, "--session", a.session, "--colab", a.colab, "--remote-out", a.remote_out, "--subdir", f"{ds}/{model}/{tier}", "--local", a.local])
            print(time.strftime("%T"), mk, "->", p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-200:], flush=True)
            if p.returncode == 0: pulled[mk] = time.strftime("%F %T"); state_f.write_text(json.dumps(pulled, indent=1))
        run([a.colab, "exec", "-s", a.session, "-f", str(side)])
        run([a.colab, "download", "-s", a.session, "/content/side.tar", str(local / "side.tar")])
        if (local / "side.tar").exists():
            run(["tar", "-xf", str(local / "side.tar"), "-C", str(local)])
        if a.until in markers and a.until in [m for m in markers]:
            if all(m in pulled for m in markers if m != "DONE_ALL" and m.split("_")[0] == "DONE" and m[5:].split("_", 1)[0] in SUBDIR):
                print(time.strftime("%T"), "reached", a.until, "and everything is pulled", flush=True); return
        time.sleep(a.interval)

if __name__ == "__main__":
    main()
