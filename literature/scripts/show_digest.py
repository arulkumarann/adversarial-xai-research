import json, sys
ids = [a for a in sys.argv[1:]]
want = set(ids)
rows = {}
for l in open("extracted/digests.jsonl"):
    d = json.loads(l)
    if d["arxiv"] in want: rows[d["arxiv"]] = d
for i in ids:
    d = rows.get(i)
    if not d: print("##", i, "NOT IN DIGESTS"); continue
    print("##", d["arxiv"], d["year"], d["title"][:95])
    ab = d["abstract"]
    j = ab.lower().find("abstract"); ab = ab[j + 8:] if 0 <= j < 400 else ab
    print("  ABS:", ab[:330].strip())
    for cat, lab in (("models","M"),("datasets","D"),("attacks","A"),("xai_methods","X"),("metrics","Q"),("defences","F")):
        det = {k:v for k,v in d["detected"][cat].items() if v[0]>0 or v[1]>=3}
        if det: print(f"  {lab}:", "; ".join(f"{k}({v[0]})" for k,v in sorted(det.items(), key=lambda x:-(x[1][0]*2+x[1][1]))[:7]))
    if d["nimg"]: print("  N:", " || ".join(x[:130] for x in d["nimg"][:2]))
