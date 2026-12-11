"""Score and filter the raw OpenAlex candidates by topic (stricter). Output: seeds/candidates_triaged.csv."""
import csv, re
from collections import Counter
csv.field_size_limit(10**9)
rows = list(csv.DictReader(open("seeds/candidates_openalex.csv", encoding="utf-8")))
ADV = r"adversari|attack|\bfool|manipulat|backdoor|poison|deceiv|fragil|vulnerab"
XAI = r"explanation|explainab|saliency|attribution|interpretab|interpretation|heat-?map|grad-?cam|\bxai\b|relevance propag|\blrp\b|integrated gradients|class activation"
EVAL = r"evaluat|metric|benchmark|faithful|toolkit|sanity|fidelity|quantitat"
IMG = r"image|vision|visual|cnn|convolution|imagenet|cifar|resnet|vgg|densenet|vit\b|classif"
CORE_CITES = ["Ghorbani2019", "Dombrowski2019", "Heo2019", "Zhang2020", "Subramanya2019", "Viering2019", "Survey", "Rieger", "Kindermans", "Sanity", "Quantus"]
def n(p, t): return len(re.findall(p, t))
def score(r):
    t = (r["title"] + " " + r["abstract"]).lower(); ti = r["title"].lower()
    adv, xai, ev, img = n(ADV, t), n(XAI, t), n(EVAL, t), n(IMG, t)
    tadv, txai = bool(re.search(ADV, ti)), bool(re.search(XAI, ti))
    ncore = sum(1 for c in CORE_CITES if "cites:" + c in r["found_by"])
    nq = r["found_by"].count("q:")
    cls = ""
    s = ncore * 2 + min(nq, 4)
    if adv >= 1 and xai >= 2 and (txai or xai >= 3):
        cls = "adv_xai"; s += 3 + (3 if txai and tadv else 0) + (1 if img else 0)
    elif xai >= 2 and ev >= 2 and txai:
        cls = "xai_eval"; s += 2 + (1 if img else 0)
    if not cls and re.search(r"autoattack|adversarial patch|patch attack|robustbench|adversarial purification|feature squeezing|randomized smoothing|input transformation", t) and int(r["cited_by"] or 0) >= 100:
        cls = "pred_attack_defence"; s += 2
    return cls, s
for r in rows: r["cls"], r["score"] = score(r)
keep = [r for r in rows if r["cls"] and r["score"] >= 8]
keep.sort(key=lambda r: (-r["score"], -int(r["cited_by"] or 0)))
print(Counter(r["cls"] for r in rows), "-> kept", len(keep), Counter(r["cls"] for r in keep))
print(Counter((r["year"] or "")[:4] for r in keep))
cols = list(rows[0].keys())
with open("seeds/candidates_triaged.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(keep)
