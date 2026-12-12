"""Upload to a private Hugging Face dataset repo. The token is injected by the network proxy; set HF_TOKEN to any placeholder.

  incremental (every checkpoint):  python hf_upload.py incremental --data DIR --dest phase1_run2
      uploads shard files listed in DIR/manifest.jsonl that were not uploaded yet (state in DIR/.hf_uploaded.json), one commit per call;
      the manifest itself is re-uploaded at most once per hour.
  folder (one-off):                python hf_upload.py folder --src DIR --dest phase0_literature"""
import argparse, json, os, time
from pathlib import Path
os.environ.setdefault("HF_TOKEN", "proxy-injected")
from huggingface_hub import CommitOperationAdd, HfApi

REPO = "arulkumarann/adversarial-xai-data"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["incremental", "folder"])
    ap.add_argument("--data"); ap.add_argument("--src"); ap.add_argument("--dest", required=True); ap.add_argument("--repo", default=REPO)
    ap.add_argument("--max-files", type=int, default=400)
    a = ap.parse_args(); api = HfApi()
    if a.mode == "folder":
        api.upload_folder(folder_path=a.src, path_in_repo=a.dest, repo_id=a.repo, repo_type="dataset", commit_message=f"upload {a.dest}")
        print("HF: folder uploaded", a.src, "->", a.dest); return
    data = Path(a.data); sf = data / ".hf_uploaded.json"
    st = json.loads(sf.read_text()) if sf.exists() else {"files": {}, "manifest_time": 0}
    man = data / "manifest.jsonl"
    if not man.exists(): print("HF: no manifest yet"); return
    todo = []
    for l in man.read_text().splitlines():
        x = json.loads(l)
        if st["files"].get(x["path"]) != x["sha256"] and (data / x["path"]).exists(): todo.append(x)
    ops, sent = [], []
    for x in todo[: a.max_files]:
        ops.append(CommitOperationAdd(path_in_repo=f"{a.dest}/{x['path']}", path_or_fileobj=str(data / x["path"]))); sent.append(x)
    if time.time() - st["manifest_time"] > 3600 and ops:
        ops.append(CommitOperationAdd(path_in_repo=f"{a.dest}/manifest.jsonl", path_or_fileobj=str(man))); st["manifest_time"] = time.time()
    if not ops: print("HF: nothing new"); return
    api.create_commit(repo_id=a.repo, repo_type="dataset", operations=ops, commit_message=f"{a.dest}: +{len(sent)} shards")
    for x in sent: st["files"][x["path"]] = x["sha256"]
    sf.write_text(json.dumps(st)); print(f"HF: uploaded {len(sent)} shards ({len(todo)-len(sent)} still queued)")

if __name__ == "__main__":
    main()
