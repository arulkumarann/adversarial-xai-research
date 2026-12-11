"""Copy everything worth keeping into Google Drive through a Colab session that has Drive mounted, verifying checksums.
Also acts as a keep-alive for that session (a small write every cycle).

    python phase1/tools/drive_sync.py --session vault2 --colab colab --data /home/user/phase1_data --corpus /home/user/corpus

Items: (dataset, model, tier) shard folders as .tar (re-copied when their shard count grows), manifest + logs, a git bundle of the
repo, and the Phase 0 corpus. Everything lands under My Drive/adversarial-xai-research/. Stop it by creating the file STOP_DRIVE_SYNC next to --data."""
import argparse, hashlib, json, subprocess, tarfile, time
from pathlib import Path

ROOT = "/content/drive/MyDrive/adversarial-xai-research"

def sha(p, blk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blk), b""): h.update(b)
    return h.hexdigest()

class Drive:
    def __init__(self, colab, session): self.colab, self.session = colab, session
    def run(self, *a): return subprocess.run([self.colab, *a], capture_output=True, text=True)
    def put(self, local: Path, rel: str, part_mb: int = 100) -> bool:
        """Upload in <=part_mb parts (large single uploads time out), re-assemble inside Drive, verify SHA-256 of the result."""
        s = sha(local); size = local.stat().st_size; part = part_mb << 20
        n = max(1, -(-size // part)); names = []
        with open(local, "rb") as f:
            for i in range(n):
                chunk = f.read(part); pf = Path("/tmp/drive_stage") / f"{local.name}.p{i:03d}"; pf.write_bytes(chunk)
                up = self.run("upload", "-s", self.session, str(pf), f"/content/_stage_{pf.name}"); pf.unlink(missing_ok=True)
                if up.returncode or "failed" in up.stdout.lower():
                    print("upload failed", pf.name, "stdout:", up.stdout[-160:], "stderr:", up.stderr[-160:], flush=True)
                    self.run("exec", "-s", self.session, "-f", self._clean(names)); return False
                names.append(f"/content/_stage_{pf.name}")
        code = (f"import os,hashlib\nnames={names!r};d='{ROOT}/{rel}';os.makedirs(os.path.dirname(d),exist_ok=True)\n"
                f"with open(d,'wb') as out:\n    for n in names:\n        out.write(open(n,'rb').read());os.remove(n)\nos.sync()\n"
                f"h=hashlib.sha256();f=open(d,'rb')\nfor b in iter(lambda:f.read(1<<20),b''):h.update(b)\nprint('SHA',h.hexdigest()=='{s}',os.path.getsize(d))")
        Path("/tmp/_dput.py").write_text(code)
        r = self.run("exec", "-s", self.session, "-f", "/tmp/_dput.py")
        ok = "SHA True" in r.stdout
        if not ok: print("verify failed", rel, r.stdout[-200:], r.stderr[-200:], flush=True)
        return ok
    def _clean(self, names):
        Path("/tmp/_dclean.py").write_text(f"import os\nfor n in {names!r}:\n    os.path.exists(n) and os.remove(n)"); return "/tmp/_dclean.py"
    def heartbeat(self):
        Path("/tmp/_hb.py").write_text(f"import time,os;os.makedirs('{ROOT}/logs',exist_ok=True);open('{ROOT}/logs/vault_heartbeat.txt','a').write(time.strftime('%F %T')+' sync cycle\\n');print('hb ok')")
        return "hb ok" in self.run("exec", "-s", self.session, "-f", "/tmp/_hb.py").stdout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True); ap.add_argument("--colab", default="colab"); ap.add_argument("--data", required=True)
    ap.add_argument("--corpus"); ap.add_argument("--repo", default="."); ap.add_argument("--interval", type=int, default=240)
    a = ap.parse_args()
    data = Path(a.data); stage_dir = Path("/tmp/drive_stage"); stage_dir.mkdir(exist_ok=True)
    state_f = data / ".drive_synced.json"; state = json.loads(state_f.read_text()) if state_f.exists() else {}
    D = Drive(a.colab, a.session)
    while not (data.parent / "STOP_DRIVE_SYNC").exists():
        t0 = time.strftime("%T"); hb = D.heartbeat()
        print(t0, "heartbeat", "ok" if hb else "FAILED (Drive session unreachable?)", flush=True)
        man = data / "manifest.jsonl"; counts = {}
        if man.exists():
            for l in man.read_text().splitlines():
                r = json.loads(l); counts[(r["dataset"], r["model"], r["tier"])] = counts.get((r["dataset"], r["model"], r["tier"]), 0) + 1
        for (ds, m, tier), n in sorted(counts.items()):
            key = f"{ds}_{m}_{tier}"; folder = data / ds / m / tier
            if not folder.exists() or state.get(key, {}).get("n") == n: continue
            tar = stage_dir / f"{key}.tar"
            with tarfile.open(tar, "w") as t: t.add(folder, arcname=f"{ds}/{m}/{tier}")
            if D.put(tar, f"phase1_data/{key}.tar"):
                state[key] = {"n": n, "sha": sha(tar), "time": time.strftime("%F %T")}; state_f.write_text(json.dumps(state, indent=1)); print(t0, "synced", key, n, "shards", flush=True)
            tar.unlink(missing_ok=True)
        side = [p for p in (man, data / "side") if p.exists()]
        if side:
            tar = stage_dir / "bookkeeping.tar"
            with tarfile.open(tar, "w") as t:
                for p in side: t.add(p, arcname=p.name)
            h = sha(tar)
            if state.get("bookkeeping", {}).get("sha") != h and D.put(tar, "logs/bookkeeping_latest.tar"):
                state["bookkeeping"] = {"sha": h, "time": time.strftime("%F %T")}; state_f.write_text(json.dumps(state, indent=1)); print(t0, "synced bookkeeping", flush=True)
        head = subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head and state.get("repo", {}).get("head") != head:
            b = stage_dir / "repo_v2_latest.bundle"
            subprocess.run(["git", "-C", a.repo, "bundle", "create", str(b), "--all"], capture_output=True)
            if b.exists() and D.put(b, "repo_backups/repo_v2_latest.bundle"):
                state["repo"] = {"head": head, "time": time.strftime("%F %T")}; state_f.write_text(json.dumps(state, indent=1)); print(t0, "synced repo", head[:7], flush=True)
            b.unlink(missing_ok=True)
        if a.corpus and Path(a.corpus).exists():
            files = sorted(p for p in Path(a.corpus).rglob("*") if p.is_file()); parts, cur, size = [], [], 0
            for f in files:
                if size + f.stat().st_size > 120 << 20 and cur: parts.append(cur); cur, size = [], 0
                cur.append(f); size += f.stat().st_size
            if cur: parts.append(cur)
            for i, grp in enumerate(parts):
                key = f"corpus_part_{i:03d}"
                if key in state: continue
                tar = stage_dir / f"{key}.tar"
                with tarfile.open(tar, "w") as t:
                    for f in grp: t.add(f, arcname=str(f.relative_to(Path(a.corpus).parent)))
                if D.put(tar, f"phase0_literature/{key}.tar"):
                    state[key] = {"sha": sha(tar), "files": len(grp), "time": time.strftime("%F %T")}; state_f.write_text(json.dumps(state, indent=1)); print(t0, "synced", key, len(grp), "files", flush=True)
                tar.unlink(missing_ok=True)
        time.sleep(a.interval)

if __name__ == "__main__":
    main()
