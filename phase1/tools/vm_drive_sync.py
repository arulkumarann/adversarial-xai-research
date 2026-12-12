"""Runs ON the Colab machine: every 5 minutes copy new or changed files to Google Drive (mounted at /content/drive).
Skips the cycle when nothing changed. Each copy is verified by SHA-256 read back from Drive. Independent of any other machine.

    nohup python phase1/tools/vm_drive_sync.py --dst phase1_run2 > /content/logs/vm_drive_sync.log 2>&1 &"""
import argparse, hashlib, json, os, shutil, time

ROOT = "/content/drive/MyDrive/adversarial-xai-research"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="phase1_run2"); ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--src", nargs="*", default=["/content/phase1_out", "/content/logs"])
    ap.add_argument("--state", default="/content/.vm_drive_state.json")
    a = ap.parse_args()
    state = json.load(open(a.state)) if os.path.exists(a.state) else {}
    last_hb = 0
    while True:
        t = time.strftime("%F %T")
        if not os.path.isdir("/content/drive/MyDrive"):
            print(t, "Drive not mounted - waiting", flush=True); time.sleep(30); continue
        copied = failed = 0; nbytes = 0
        for src in a.src:
            for dp, _, fn in os.walk(src):
                for f in fn:
                    p = os.path.join(dp, f)
                    if f.endswith(".tmp.npz") or ".tmp" in f: continue
                    try: st = os.stat(p)
                    except OSError: continue
                    sig = [st.st_size, int(st.st_mtime)]
                    if state.get(p) == sig: continue
                    if time.time() - st.st_mtime < 3: continue  # still being written
                    dst = os.path.join(ROOT, a.dst, os.path.basename(src.rstrip("/")), os.path.relpath(p, src))
                    try:
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        want = sha(p); tmp = dst + ".part"
                        shutil.copyfile(p, tmp); os.replace(tmp, dst)
                        if sha(dst) != want: raise IOError("checksum mismatch after copy")
                        state[p] = sig; copied += 1; nbytes += st.st_size
                    except Exception as e:
                        failed += 1; print(t, "COPY FAILED", p, repr(e)[:120], flush=True)
        if copied or failed:
            json.dump(state, open(a.state, "w")); print(t, f"synced {copied} files ({nbytes/1e6:.1f} MB), {failed} failed", flush=True)
        if time.time() - last_hb > 1800:
            open(os.path.join(ROOT, "logs", "vm_heartbeat.txt"), "a").write(t + " alive\n") if os.path.isdir(os.path.join(ROOT, "logs")) else None; last_hb = time.time()
        time.sleep(a.interval)

if __name__ == "__main__":
    main()
