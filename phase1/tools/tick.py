"""One 5-minute checkpoint. Run it repeatedly (a timer wakes the working session; nothing here depends on a long-lived process).

    python phase1/tools/tick.py --session p2 --colab colab --data /home/user/phase1_data_run2

1. checks the Colab session is alive,
2. downloads ONLY shards that are new on the VM (in <=120 MB tar parts), verifies every SHA-256, merges the manifest,
3. writes phase1/runlog/status.json (small) and commits + pushes it to GitHub ONLY if something changed,
4. prints one line of status and exits non-zero if the session is dead or a checksum failed.
Big arrays are never pushed to GitHub (file/repo limits); they go to Drive from the VM (vm_drive_sync.py) and stay in --data."""
import argparse, hashlib, json, os, subprocess, tarfile, time
from pathlib import Path

PART = 120 << 20

def run(cmd, **kw): return subprocess.run(cmd, capture_output=True, text=True, **kw)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True); ap.add_argument("--colab", default="colab"); ap.add_argument("--data", required=True)
    ap.add_argument("--remote-out", default="/content/phase1_out"); ap.add_argument("--repo", default="/home/user/adversarial-xai-research")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    data, repo = Path(a.data), Path(a.repo); data.mkdir(parents=True, exist_ok=True)
    alive = a.session in run([a.colab, "sessions"]).stdout
    if not alive:
        print("TICK: SESSION DEAD:", a.session); raise SystemExit(2)
    # remote manifest + small status bundle
    Path("/tmp/_t_probe.py").write_text(
        "import os,json,subprocess\nR='%s'\nm=os.path.join(R,'manifest.jsonl')\nlines=open(m).read().splitlines() if os.path.exists(m) else []\n"
        "s=lambda c:subprocess.run(c,shell=True,capture_output=True,text=True).stdout\n"
        "print('J'+json.dumps({'n':len(lines),'overnight':s('tail -n 6 /content/logs/overnight.log'),'drive':s('tail -n 3 /content/logs/vm_drive_sync.log'),'fail':s('wc -l < %s/failures.jsonl 2>/dev/null').strip(),'done':sorted(f for f in os.listdir(R) if f.startswith('DONE_')) if os.path.isdir(R) else []}))" % (a.remote_out, a.remote_out))
    r = run([a.colab, "exec", "-s", a.session, "-f", "/tmp/_t_probe.py"])
    try: probe = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("J"))[1:])
    except Exception: print("TICK: probe failed", r.stdout[-200:], r.stderr[-200:]); raise SystemExit(3)
    local_man = data / "manifest.jsonl"; have = {}
    if local_man.exists():
        for l in local_man.read_text().splitlines():
            x = json.loads(l); have[x["path"]] = x
    new_shards = 0; bad = 0
    if probe["n"] > len(have):
        rm = Path("/tmp/_t_remote_manifest.jsonl")
        run([a.colab, "download", "-s", a.session, f"{a.remote_out}/manifest.jsonl", str(rm)])
        remote = [json.loads(l) for l in rm.read_text().splitlines() if l.strip()]
        todo = [x for x in remote if x["path"] not in have or not (data / x["path"]).exists()]
        groups, cur, size = [], [], 0
        for x in todo:
            if size + x["bytes"] > PART and cur: groups.append(cur); cur, size = [], 0
            cur.append(x); size += x["bytes"]
        if cur: groups.append(cur)
        for gi, grp in enumerate(groups):
            paths = [x["path"] for x in grp]
            Path("/tmp/_t_tar.py").write_text(f"import tarfile,os\nos.chdir('{a.remote_out}')\nt=tarfile.open('/content/_tick_{gi}.tar','w')\nfor p in {paths!r}: t.add(p)\nt.close()\nprint('ok')")
            if "ok" not in run([a.colab, "exec", "-s", a.session, "-f", "/tmp/_t_tar.py"]).stdout: print("TICK: tar failed on VM"); continue
            lt = Path(f"/tmp/_tick_{gi}.tar")
            d = run([a.colab, "download", "-s", a.session, f"/content/_tick_{gi}.tar", str(lt)])
            if d.returncode or not lt.exists(): print("TICK: download failed", d.stdout[-150:]); continue
            with tarfile.open(lt) as t: t.extractall(data)
            lt.unlink()
            for x in grp:
                if sha(data / x["path"]) != x["sha256"]: bad += 1; print("TICK: CHECKSUM MISMATCH", x["path"])
                else: have[x["path"]] = x; new_shards += 1
        local_man.write_text("".join(json.dumps(v) + "\n" for v in have.values()))
    # status
    from collections import Counter
    cnt = Counter(f"{v['dataset']}/{v['model']}/{v['tier']}" for v in have.values())
    status = dict(updated=time.strftime("%F %T"), session=a.session, shards_on_vm=probe["n"], shards_local_verified=len(have), per_group=dict(sorted(cnt.items())),
                  stage_markers=probe["done"], failures_logged=probe["fail"], overnight_log_tail=probe["overnight"].strip().splitlines()[-4:], vm_drive_sync_tail=probe["drive"].strip().splitlines()[-2:])
    sf = repo / "phase1/runlog/status.json"; sf.parent.mkdir(parents=True, exist_ok=True)
    key = lambda s: json.dumps({k: v for k, v in s.items() if k != "updated"}, sort_keys=True)
    old = json.loads(sf.read_text()) if sf.exists() else {}
    changed = key(status) != key(old)
    if changed:
        sf.write_text(json.dumps(status, indent=1))
        if not a.no_push:
            run(["git", "-C", str(repo), "add", "phase1/runlog/status.json"])
            run(["git", "-C", str(repo), "commit", "-q", "-m", f"Run status: {len(have)} shards verified ({status['updated']})"])
            p = run(["git", "-C", str(repo), "push", "-q", "origin", "adversarial-xai-benchmark-v2"])
            if p.returncode: print("TICK: git push failed:", p.stderr[-200:])
    hf = run(["/home/user/venv/bin/python", str(repo / "phase1/tools/hf_upload.py"), "incremental", "--data", str(data), "--dest", "phase1_run2"])
    hf_msg = (hf.stdout.strip().splitlines() or [""])[-1] if hf.returncode == 0 else "HF UPLOAD FAILED: " + (hf.stderr.strip().splitlines() or ["?"])[-1][:160]
    print("TICK:", hf_msg)
    print(f"TICK: vm={probe['n']} local={len(have)} new={new_shards} bad={bad} changed={changed} drive={status['vm_drive_sync_tail'][-1:] } stages={len(probe['done'])}")
    raise SystemExit(1 if bad else 0)

if __name__ == "__main__":
    main()
