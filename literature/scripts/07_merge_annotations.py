"""Merge: master metadata + automatic detection (digests) + hand annotations -> papers.csv (the Phase 0 deliverable).
Hand annotations (annotations/*.py, each defines ANN = {key: {...}}) override automatic fields."""
import csv, json, glob, importlib.util, os, re
csv.field_size_limit(10**9)
master = {re.sub(r"[^a-z0-9]+", " ", r["title"].lower()).strip()[:80]: r for r in csv.DictReader(open("seeds/master_candidates.csv", encoding="utf-8"))}
src = json.load(open("sources.json"))
dig = {}
for l in open("extracted/digests.jsonl"):
    d = json.loads(l); dig[d["key"]] = d
ann = {}
for f in sorted(glob.glob("annotations/ann_*.py")):
    spec = importlib.util.spec_from_file_location("a", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for k, v in m.ANN.items(): ann[k] = v   # k = arXiv id (preferred) or normalised title prefix
COLS = ["id", "title", "year", "venue", "authors", "arxiv", "doi", "category", "modality", "threat_model", "access", "attacks_used", "budget_norm", "models", "datasets", "xai_methods", "metrics",
        "defence_studied", "n_images", "compares_attacks", "compares_xai", "benchmark_style", "empirical", "theory", "key_finding", "code", "read_status", "annotation", "cited_by", "sources"]
def top(d, cat, k=8):
    det = d["detected"][cat]; return "; ".join(n for n, c in sorted(det.items(), key=lambda x: -x[1][0])[:k] if c[0] > 0)
rows = []
for key, m in master.items():
    st = src.get(key, {}); d = dig.get(key)
    a = ann.get(st.get("arxiv") or "", ann.get(key, {}))
    r = {c: "" for c in COLS}
    r.update(id=st.get("arxiv") or "", title=m["title"], year=m["year"], venue=m["venue"], authors=m["authors"][:120], arxiv=st.get("arxiv") or m["arxiv"], doi=m["doi"], cited_by=m["cited_by"], sources=m["sources"][:100])
    r["read_status"] = "full_text" if d else ("abstract_only" if m["abstract"] else "metadata_only")
    if d:
        r.update(attacks_used=top(d, "attacks"), models=top(d, "models"), datasets=top(d, "datasets"), xai_methods=top(d, "xai_methods"), metrics=top(d, "metrics"), defence_studied=top(d, "defences"))
        r["annotation"] = "auto"
    if a:
        r.update({k: v for k, v in a.items() if k in COLS}); r["annotation"] = "manual"
    rows.append(r)
rows.sort(key=lambda r: (r["annotation"] != "manual", -(int(r["cited_by"]) if str(r["cited_by"]).isdigit() else 0)))
with open("papers.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), Counter(r["read_status"] for r in rows), Counter(r["annotation"] for r in rows))
