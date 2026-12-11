"""Collect candidate papers from OpenAlex: keyword searches + papers citing the core works.
Writes seeds/candidates_openalex.csv (raw, unfiltered; triage happens later). No personal data is sent."""
import requests, time, csv, json, sys, re
BASE = "https://api.openalex.org/works"
SEL = "id,doi,title,publication_year,cited_by_count,primary_location,best_oa_location,locations,ids,abstract_inverted_index,type,authorships"
def abstract(inv):
    if not inv: return ""
    pos = {}
    for w, ps in inv.items():
        for p in ps: pos[p] = w
    return " ".join(pos[i] for i in sorted(pos))
def get(params, retries=5):
    for k in range(retries):
        r = requests.get(BASE, params=params, timeout=60)
        if r.status_code == 200: return r.json()
        time.sleep(2 * (k + 1))
    return {"results": [], "meta": {}}
def arxiv_id(w):
    cands = []
    for loc in (w.get("locations") or []):
        for key in ("landing_page_url", "pdf_url"):
            u = (loc or {}).get(key) or ""
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+/[0-9]{7})", u)
            if m: cands.append(m.group(1))
    doi = (w.get("doi") or "")
    m = re.search(r"arxiv\.(\d{4}\.\d{4,5})", doi, re.I)
    if m: cands.append(m.group(1))
    return cands[0] if cands else ""
cands = {}
def add(w, why):
    wid = w["id"].split("/")[-1]
    d = cands.setdefault(wid, dict(openalex=wid, title=w.get("title") or "", year=w.get("publication_year"), cited_by=w.get("cited_by_count"),
        doi=w.get("doi") or "", arxiv=arxiv_id(w),
        venue=(((w.get("primary_location") or {}).get("source")) or {}).get("display_name", ""),
        pdf=((w.get("best_oa_location") or {}).get("pdf_url")) or "",
        authors="; ".join(a["author"]["display_name"] for a in (w.get("authorships") or [])[:6]),
        abstract=abstract(w.get("abstract_inverted_index")), found_by=[]))
    if why not in d["found_by"]: d["found_by"].append(why)
QUERIES = [
 "adversarial attack on explanations of neural networks saliency maps",
 "fooling neural network interpretations adversarial",
 "robustness of feature attribution adversarial perturbation image",
 "Grad-CAM adversarial manipulation",
 "explanation manipulation adversarial examples saliency maps",
 "adversarial attacks and defenses on interpretation deep learning",
 "adversarial robustness saliency map stability",
 "attacking explanation methods image classifiers attribution",
 "evaluation of attribution methods faithfulness benchmark images",
 "XAI evaluation metrics deletion insertion image classification",
 "benchmark robustness of explanations adversarial image classification",
 "attribution robustness vision transformer adversarial",
 "adversarial patch Grad-CAM explanation heatmap",
 "explanation recovery after adversarial defense preprocessing",
 "adversarial purification saliency explanation",
 "adversarial training interpretability saliency maps gradient alignment",
 "detecting adversarial examples using explanations saliency",
 "layer-wise relevance propagation adversarial robustness",
 "explanation similarity metric top-k intersection rank correlation adversarial",
 "explanation-aware adversarial attack targeted saliency",
 "certified robust explanations attribution",
 "AutoAttack ensemble parameter-free adversarial robustness evaluation",
 "adversarial patch attack physical",
 "input transformation defense adversarial JPEG compression bit depth",
 "diffusion models adversarial purification",
 "robustness benchmark adversarial image classifiers RobustBench",
 "quantitative evaluation of explanations toolkit",
 "explanation faithfulness under adversarial attack comparison of attacks",
 "adversarial attacks transfer to explanations black-box saliency",
 "interpretation consistency adversarial examples explanation shift",
]
for q in QUERIES:
    for page in (1, 2, 3):
        d = get({"search": q, "per-page": 100, "page": page, "select": SEL, "filter": "publication_year:2017-2026"})
        for w in d.get("results", []): add(w, "q:" + q)
        time.sleep(0.2)
    print(len(cands), "after", q[:60], flush=True)
# papers citing the core works
CORE = {"Ghorbani2019": "Interpretation of Neural Networks Is Fragile", "Dombrowski2019": "Explanations can be manipulated and geometry is to blame",
        "Heo2019": "Fooling Neural Network Interpretations via Adversarial Model Manipulation", "Zhang2020": "Interpretable Deep Learning under Fire",
        "Subramanya2019": "Fooling Network Interpretation in Image Classification", "Viering2019": "How to Manipulate CNNs to Make Them Lie: the GradCAM Case",
        "Survey": "Adversarial attacks and defenses in explainable artificial intelligence: A survey", "Quantus": "Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural Network Explanations",
        "Sanity": "Sanity Checks for Saliency Maps", "Kindermans": "The (Un)reliability of saliency methods", "Rieger": "A simple defense against adversarial attacks on heatmap explanations",
        "GradCAM": "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization", "AutoAttack": "Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks"}
core_ids = {}
for k, t in CORE.items():
    d = get({"search": t, "per-page": 3, "select": "id,title,cited_by_count"})
    best = d.get("results", [{}])[0] if d.get("results") else {}
    if best: core_ids[k] = (best["id"].split("/")[-1], best["title"], best["cited_by_count"])
print(json.dumps(core_ids, indent=1))
json.dump(core_ids, open("seeds/openalex_core_ids.json", "w"), indent=1)
for k, (wid, t, n) in core_ids.items():
    page = 1; got = 0
    while got < 600:
        d = get({"filter": f"cites:{wid},publication_year:2019-2026", "per-page": 100, "page": page, "select": SEL, "sort": "cited_by_count:desc"})
        res = d.get("results", [])
        if not res: break
        for w in res: add(w, "cites:" + k)
        got += len(res); page += 1; time.sleep(0.2)
    print(k, "citing fetched", got, "total cands", len(cands), flush=True)
with open("seeds/candidates_openalex.csv", "w", newline="", encoding="utf-8") as f:
    cols = ["openalex", "title", "year", "cited_by", "doi", "arxiv", "venue", "pdf", "authors", "found_by", "abstract"]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for d in cands.values():
        d = dict(d); d["found_by"] = " | ".join(d["found_by"]); w.writerow({c: d[c] for c in cols})
print("TOTAL", len(cands))
