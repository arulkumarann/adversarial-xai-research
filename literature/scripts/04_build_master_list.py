"""Merge: seed list (survey GitHub list) + hand-triaged OpenAlex candidates + named foundation papers -> seeds/master_candidates.csv"""
import csv, re, json, time, requests
csv.field_size_limit(10**9)
tri = list(csv.DictReader(open("seeds/candidates_triaged.csv", encoding="utf-8")))
# indices into candidates_triaged.csv chosen by manual title review (adversarial XAI, defences, robustness/faithfulness evaluation, surveys, XAI-guided detection)
KEEP = [0,1,2,3,4,5,6,7,9,10,11,12,13,15,16,17,18,19,20,21,22,23,24,25,26,27,29,30,32,33,34,36,37,38,39,40,41,43,44,45,46,47,48,49,50,51,53,54,56,57,58,60,61,62,65,66,67,68,70,71,72,73,75,77,79,80,81,82,84,85,86,87,88,89,93,97,99,100,103,104,105,107,108,110,114,115,125,126,129,130,132,134,136,137,138,139,140,141,144,147,149,150,156,160,162,164,165,169,170,174,177,178,179,183,186,192,193,200,201,206,208,211,216,217,218,219,222,223,225,227,232,238,239,240,241,243,247,254,256,258,259,263,264,267,268,270,272,273,281,283,285,286,287,293,294,302,305,306,308,313,314,317,318,319,322,331,340,342,347,349,356,357,361,364,365,372,374,381,385,392,394,397,399,400,401,402,406,408,410,413,417,424,429,432,435,437,445,452,456,458,460,467,475,476,492,493,501,503,504,509,519]
EXTRAS = [  # named foundation papers: attacks, defences, explanation methods, metrics, toolkits
 "Explaining and Harnessing Adversarial Examples","Towards Deep Learning Models Resistant to Adversarial Attacks","Adversarial Examples in the Physical World",
 "Towards Evaluating the Robustness of Neural Networks","DeepFool: a simple and accurate method to fool deep neural networks",
 "Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks","Square Attack: a query-efficient black-box adversarial attack via random search",
 "Minimally distorted Adversarial Examples with a Fast Adaptive Boundary Attack","Adversarial Patch","LaVAN: Localized and Visible Adversarial Noise",
 "Patch-wise Attack for Fooling Deep Neural Network","Evading Defenses to Transferable Adversarial Examples by Translation-Invariant Attacks",
 "Boosting Adversarial Attacks with Momentum","The Limitations of Deep Learning in Adversarial Settings","Adversarial Training for Free!","RobustBench: a standardized adversarial robustness benchmark",
 "Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples","Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks",
 "Countering Adversarial Images using Input Transformations","Mitigating Adversarial Effects Through Randomization","Defense against Adversarial Attacks Using High-Level Representation Guided Denoiser",
 "A study of the effect of JPG compression on adversarial images","Certified Adversarial Robustness via Randomized Smoothing","Diffusion Models for Adversarial Purification",
 "Adversarial Purification with Score-based Generative Models","Robustness May Be at Odds with Accuracy","Do Adversarially Robust ImageNet Models Transfer Better?",
 "Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks","Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks","Learning Deep Features for Discriminative Localization",
 "Axiomatic Attribution for Deep Networks","SmoothGrad: removing noise by adding noise","On Pixel-Wise Explanations for Non-Linear Classifier Decisions by Layer-Wise Relevance Propagation",
 "A Unified Approach to Interpreting Model Predictions","Why Should I Trust You? Explaining the Predictions of Any Classifier","Learning Important Features Through Propagating Activation Differences",
 "Transformer Interpretability Beyond Attention Visualization","Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers","Quantifying Attention Flow in Transformers",
 "RISE: Randomized Input Sampling for Explanation of Black-box Models","A Benchmark for Interpretability Methods in Deep Neural Networks","Towards better understanding of gradient-based attribution methods for Deep Neural Networks",
 "Top-down Neural Attention by Excitation Backprop","Sanity Checks for Saliency Maps","Interpretable Explanations of Black Boxes by Meaningful Perturbation","Real Time Image Saliency for Black Box Classifiers",
 "Evaluating the Visualization of What a Deep Neural Network Has Learned","Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural Network Explanations and Beyond",
 "OpenXAI: Towards a Transparent Evaluation of Model Explanations","Captum: A unified and generic model interpretability library for PyTorch","Zennit: Explaining Neural Networks with Pytorch",
 "Towards Robust Interpretability with Self-Explaining Neural Networks","On the Robustness of Interpretability Methods","A Consistent and Efficient Evaluation Strategy for Attribution Methods",
 "Evaluating Feature Importance Estimates","Faithfulness-Aware Evaluation: Evaluating Explanations via Faithfulness Correlation","Evaluating and Aggregating Feature-based Model Explanations",
 "Do Feature Attribution Methods Correctly Attribute Features?","Metrics for Explainable AI: Challenges and Prospects","Towards a Rigorous Evaluation of XAI Methods on Time Series",
 "A Rigorous Study of the Evaluation of Explanation Methods: Quantus","Focus on the Right Regions: on the localisation of explanations","Sanity Simulations for Saliency Methods",
 "Explaining Explanations in AI","Towards Better Understanding of Adversarial Robustness of Explanation: Max-sensitivity","Sensitivity of attribution methods to input perturbation Sensitivity-n",
 "Towards Better Explanations of Class Activation Mapping","Explaining the Explainers in Graph Neural Networks","Vision Transformers adversarial robustness explanation evaluation attribution",
 "Understanding Adversarial Attacks on Vision Transformers attention","Are Vision Transformers Robust to Patch Perturbations?","On the Robustness of Vision Transformers to Adversarial Examples",
 "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale","EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks","Densely Connected Convolutional Networks","Deep Residual Learning for Image Recognition",
 "Very Deep Convolutional Networks for Large-Scale Image Recognition","Imagenet large scale visual recognition challenge","Explaining Adversarial Vulnerability with a Data Sparsity Hypothesis",
]
seed = list(csv.DictReader(open("seeds/seed_hbaniecki_list.csv", encoding="utf-8")))
def norm(t): return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
master = {}
def put(k, **d):
    cur = master.setdefault(k, dict(title="", year="", venue="", authors="", arxiv="", doi="", pdf="", cited_by="", openalex="", abstract="", sources=[]))
    for kk, v in d.items():
        if kk == "sources": cur["sources"] += [x for x in v if x not in cur["sources"]]
        elif v and not cur.get(kk): cur[kk] = v
for s in seed:
    am = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})", s["url"]) or re.search(r"arXiv\.([0-9]{4}\.[0-9]{4,5})", s["url"], re.I)
    put(norm(s["title"]), title=s["title"], year=s["year"], venue=s["venue"], authors=s["authors"], arxiv=am.group(1) if am else "", doi=s["url"] if "doi.org" in s["url"] else "", pdf="", sources=["seed:" + s["seed_section"]])
for i in KEEP:
    r = tri[i]
    put(norm(r["title"]), title=r["title"], year=r["year"], venue=r["venue"], authors=r["authors"], arxiv=r["arxiv"], doi=r["doi"], pdf=r["pdf"], cited_by=r["cited_by"], openalex=r["openalex"], abstract=r["abstract"], sources=["openalex_triage:" + r["found_by"][:80]])
# extras: resolve through OpenAlex by title
def oa_lookup(t):
    for k in range(4):
        try:
            r = requests.get("https://api.openalex.org/works", params={"search": t, "per-page": 3, "select": "id,doi,title,publication_year,cited_by_count,locations,primary_location,best_oa_location,authorships,abstract_inverted_index"}, timeout=60)
            if r.status_code == 200: return r.json().get("results", [])
        except Exception: pass
        time.sleep(2)
    return []
import importlib.util, sys
spec = importlib.util.spec_from_file_location("ox", "scripts/02_openalex_expand.py")
def arxiv_of(w):
    for loc in (w.get("locations") or []):
        for key in ("landing_page_url", "pdf_url"):
            u = (loc or {}).get(key) or ""
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+/[0-9]{7})", u)
            if m: return m.group(1)
    return ""
def abstract(inv):
    if not inv: return ""
    pos = {}
    for w, ps in inv.items():
        for p in ps: pos[p] = w
    return " ".join(pos[i] for i in sorted(pos))
unresolved = []
for t in EXTRAS:
    res = oa_lookup(t); time.sleep(0.15)
    best = None
    for w in res:
        a, b = set(norm(w.get("title") or "").split()), set(norm(t).split())
        if a and len(a & b) / max(len(a | b), 1) > 0.6: best = w; break
    if not best:
        unresolved.append(t); put(norm(t), title=t, sources=["extra_unresolved"]); continue
    put(norm(best["title"]), title=best["title"], year=best.get("publication_year") or "", arxiv=arxiv_of(best), doi=best.get("doi") or "", cited_by=best.get("cited_by_count") or "", openalex=best["id"].split("/")[-1],
        pdf=((best.get("best_oa_location") or {}).get("pdf_url")) or "", authors="; ".join(a["author"]["display_name"] for a in (best.get("authorships") or [])[:6]),
        venue=(((best.get("primary_location") or {}).get("source")) or {}).get("display_name", ""), abstract=abstract(best.get("abstract_inverted_index")), sources=["extra"])
rows = []
for k, d in master.items():
    d = dict(d); d["sources"] = " | ".join(d["sources"]); rows.append(d)
cols = ["title", "year", "venue", "authors", "arxiv", "doi", "pdf", "cited_by", "openalex", "abstract", "sources"]
with open("seeds/master_candidates.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print("master:", len(rows), "| with arxiv id:", sum(1 for r in rows if r["arxiv"]), "| unresolved extras:", len(unresolved))
print(unresolved)
