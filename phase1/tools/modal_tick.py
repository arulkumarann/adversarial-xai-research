"""5-minute checkpoint for the Modal run. Needs only HTTPS (no Modal client):
  1. asks the deployed control endpoint for status (the proxy adds the x-control-token header),
  2. counts shards already stored in the private Hugging Face dataset (the permanent copy),
  3. writes phase1/runlog/modal_status.json and commits + pushes it ONLY if something changed.

    python phase1/tools/modal_tick.py --url https://<workspace>--advxai-phase1-control.modal.run
    python phase1/tools/modal_tick.py --url ... --action start      # or smoke / stop"""
import argparse, json, os, subprocess, time
from collections import Counter
from pathlib import Path
import requests

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--action", default="status")
    ap.add_argument("--repo", default="/home/user/adversarial-xai-research"); ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--passes", default="50,100"); ap.add_argument("--expensive", default="10,20"); ap.add_argument("--model", default="resnet50")
    a = ap.parse_args()
    body = {"action": a.action}
    if a.action == "start": body.update(passes=[int(x) for x in a.passes.split(",")], expensive=[int(x) for x in a.expensive.split(",")])
    if a.action == "smoke": body["model"] = a.model
    try:
        r = requests.post(a.url, json=body, headers={"x-control-token": os.environ.get("CONTROL_TOKEN", "proxy-injected")}, timeout=120)
        r.raise_for_status(); resp = r.json()
    except Exception as e:
        print("MODAL TICK: control endpoint FAILED:", repr(e)[:200]); raise SystemExit(2)
    if a.action != "status": print("MODAL:", a.action, json.dumps(resp)[:400]); return
    os.environ.setdefault("HF_TOKEN", "proxy-injected")
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files("arulkumarann/adversarial-xai-data", repo_type="dataset") if f.startswith("phase1_run3/") and f.endswith(".npz")]
    per = Counter("/".join(f.split("/")[1:4]) for f in files)
    status = dict(updated=time.strftime("%F %T"), calls=resp.get("calls"), models=resp.get("models"), hf_shards_total=len(files), hf_per_group=dict(sorted(per.items())))
    key = lambda s: json.dumps({k: v for k, v in s.items() if k != "updated"}, sort_keys=True, default=str)
    sf = Path(a.repo) / "phase1/runlog/modal_status.json"; sf.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(sf.read_text()) if sf.exists() else {}
    changed = key(status) != key(old)
    if changed:
        sf.write_text(json.dumps(status, indent=1, default=str))
        if not a.no_push:
            subprocess.run(["git", "-C", a.repo, "add", str(sf)]); subprocess.run(["git", "-C", a.repo, "commit", "-q", "-m", f"Modal run status: {len(files)} shards in Hugging Face ({status['updated']})"])
            p = subprocess.run(["git", "-C", a.repo, "push", "-q", "origin", "adversarial-xai-benchmark-v2"], capture_output=True, text=True)
            if p.returncode: print("MODAL TICK: git push failed", p.stderr[-150:])
    fin = {k: v.get("finished") for k, v in (resp.get("calls") or {}).items()}
    print(f"MODAL TICK: hf_shards={len(files)} changed={changed} calls={fin} shards_on_volume={ {m: v['shards_on_volume'] for m, v in (resp.get('models') or {}).items()} }")

if __name__ == "__main__":
    main()
