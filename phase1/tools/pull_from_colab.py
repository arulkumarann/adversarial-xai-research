"""Pull finished Phase 1 shards from a Colab session into a local folder and verify every checksum.

    python phase1/tools/pull_from_colab.py --session p1 --subdir imagenet/resnet50/cheap --local /home/user/phase1_data

Uses the `colab` CLI (google-colab-cli). It tars <remote_out>/<subdir> + the manifest on the VM, downloads, extracts, and
re-computes the SHA-256 of every shard listed in manifest.jsonl."""
import argparse, hashlib, json, subprocess, sys, tarfile
from pathlib import Path

def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-500:], r.stderr[-500:]); raise SystemExit(r.returncode)
    return r.stdout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True); ap.add_argument("--subdir", required=True)
    ap.add_argument("--remote-out", default="/content/phase1_out"); ap.add_argument("--local", required=True)
    ap.add_argument("--colab", default="colab")
    a = ap.parse_args()
    tag = a.subdir.replace("/", "_"); remote_tar = f"/content/pull_{tag}.tar"
    script = f"import tarfile,os;t=tarfile.open('{remote_tar}','w');os.chdir('{a.remote_out}');t.add('{a.subdir}');t.add('manifest.jsonl');t.close();print(os.path.getsize('{remote_tar}'))"
    Path("/tmp/_mk_tar.py").write_text(script)
    print("tar on VM:", sh([a.colab, "exec", "-s", a.session, "-f", "/tmp/_mk_tar.py"]).strip())
    local = Path(a.local); local.mkdir(parents=True, exist_ok=True); lt = local / f"pull_{tag}.tar"
    sh([a.colab, "download", "-s", a.session, remote_tar, str(lt)])
    with tarfile.open(lt) as t: t.extractall(local)
    lt.unlink()
    bad = checked = 0
    for line in (local / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line); p = local / r["path"]
        if not p.exists() or not str(r["path"]).startswith(a.subdir): continue
        checked += 1
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]: bad += 1; print("CHECKSUM MISMATCH", p)
    print(f"verified {checked} shards, {bad} bad"); sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
