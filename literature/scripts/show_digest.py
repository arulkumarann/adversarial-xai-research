import json, sys
ids = set(sys.argv[1:])
for l in open("extracted/digests.jsonl"):
    d = json.loads(l)
    if ids and d["arxiv"] not in ids: continue
    print("="*90); print(d["arxiv"], d["year"], d["title"][:110]); print("ABS:", d["abstract"][:520])
    for cat in ("models","datasets","attacks","xai_methods","metrics","defences"):
        det = {k:v for k,v in d["detected"][cat].items() if v[0]>0 or v[1]>=3}
        if det: print(f"  {cat}:", "; ".join(f"{k}({v[0]}/{v[1]})" for k,v in sorted(det.items(), key=lambda x:-(x[1][0]*2+x[1][1]))[:8]))
    if d["nimg"]: print("  NIMG:", " || ".join(x[:150] for x in d["nimg"][:2]))
