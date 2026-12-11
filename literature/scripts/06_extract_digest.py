"""For every paper with a downloaded full text: detect models/datasets/attacks/XAI/metrics/defences in the experiment region,
keep evidence snippets and image-count mentions. Output extracted/digests.jsonl and extracted/auto_table.csv.
Detection is automatic (keyword-based) and is later reviewed/corrected by hand."""
import json, os, re, csv, sys
from vocab import V, compile_all
C = compile_all()
state = json.load(open("sources.json"))
os.makedirs("extracted", exist_ok=True)
def split_sections(txt):
    low = txt.lower()
    refs = max([m.start() for m in re.finditer(r"\n\s*(?:\d+\.?\s*)?references\s*\n", low)] or [len(txt)])
    body = txt[:refs]
    m = re.search(r"\n\s*(?:\d+\.?\s+|[IVX]+\.?\s+)?(?:experiments?|experimental (?:setup|setting|results|evaluation)|evaluation|empirical (?:evaluation|study))\b", body, re.I)
    exp = body[m.start():] if m and m.start() > len(body) * 0.15 else body
    return body, exp
def abstract_of(txt):
    m = re.search(r"abstract\W{0,10}\n?(.{200,2200}?)(?:\n\s*\n\s*(?:1\.?\s+)?introduction|\n\s*keywords|index terms)", txt, re.I | re.S)
    a = m.group(1) if m else txt[:1800]
    return " ".join(a.split())[:1800]
def snippets(pattern, text, n=3, w=140):
    out = []
    for m in pattern.finditer(text):
        s = max(0, m.start() - w); e = min(len(text), m.end() + w)
        out.append(" ".join(text[s:e].split()))
        if len(out) >= n: break
    return out
rows, js = [], open("extracted/digests.jsonl", "w")
for key, st in state.items():
    if st.get("status") != "ok" or not os.path.exists(st.get("txt", "")): continue
    txt = open(st["txt"], encoding="utf-8", errors="ignore").read()
    body, exp = split_sections(txt)
    d = dict(key=key, title=st["title"], year=st["year"], arxiv=st.get("arxiv"), chars=len(txt), abstract=abstract_of(txt), detected={}, evidence={}, nimg=[])
    for cat in ("models", "datasets", "attacks", "xai_methods", "metrics", "defences"):
        det, ev = {}, {}
        for name, rx in C[cat].items():
            n_exp, n_all = len(rx.findall(exp)), len(rx.findall(body))
            if n_all:
                det[name] = [n_exp, n_all]
                if n_exp: ev[name] = snippets(rx, exp, 2)
        d["detected"][cat] = det; d["evidence"][cat] = ev
    rx = re.compile(V["thresholds"]["nimg"], re.I)
    d["nimg"] = [" ".join(exp[max(0, m.start() - 90):m.end() + 60].split()) for m in rx.finditer(exp)
                 if re.search(r"\d{2,}", m.group(1)) and re.search(r"random|select|sampl|test|evaluat|subset|use|ran|average|imagenet|cifar|valid", exp[max(0, m.start() - 90):m.end() + 60], re.I)][:6]
    js.write(json.dumps(d) + "\n")
    top = lambda cat, k=8: "; ".join(f"{n}({c[0]})" for n, c in sorted(d["detected"][cat].items(), key=lambda x: -x[1][0])[:k] if c[0] > 0)
    rows.append(dict(title=d["title"], year=d["year"], arxiv=d["arxiv"], models=top("models"), datasets=top("datasets"), attacks=top("attacks"), xai=top("xai_methods"), metrics=top("metrics"), defences=top("defences")))
js.close()
with open("extracted/auto_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("digested", len(rows))
