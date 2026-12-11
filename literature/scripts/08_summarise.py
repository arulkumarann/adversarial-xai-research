"""Frequency tables from papers.csv (image-domain adversarial-XAI related papers) -> summary/*.csv and summary/tables.md"""
import csv, re, os
from collections import Counter
csv.field_size_limit(10**9)
rows = list(csv.DictReader(open("papers.csv", encoding="utf-8")))
os.makedirs("summary", exist_ok=True)
CORE = {"attack_on_explanation", "defence_expl", "explanation_evaluation_metric", "defence_detection_with_explanations", "explanation_evaluation_metric", "xai_guided_attack", "evaluation_metric_robustness", "explanation_evaluation_metric_robustness", "robustness_interpretability_link", "explanation_robust_method", "explanation_robustness_analysis", "evaluation_metric_critique"}
def is_img(r): return r["modality"].startswith("image") or r["modality"] in ("image", "image + tabular", "image + text", "image + medical")
def split(v): return [x.strip() for x in re.split(r";", v) if x.strip()]
def norm(x):
    x = re.sub(r"\s*\(.*?\)\s*$", "", x).strip()
    return x
groups = {"A_attack_on_explanation": lambda r: r["category"] == "attack_on_explanation", "B_defence_of_explanation": lambda r: r["category"] == "defence_expl",
          "C_evaluation_robustness_metrics": lambda r: r["category"] in ("explanation_evaluation_metric", "evaluation_metric_robustness", "robustness_interpretability_link", "explanation_robustness_analysis")}
out = ["# Frequency tables (image-domain papers only; counts = number of papers)\n",
       "Automatic detection (keyword rules) on the experiment sections plus hand annotations. Treat counts as indicative, not exact.\n"]
for g, fn in groups.items():
    sel = [r for r in rows if fn(r) and is_img(r) and r["read_status"] == "full_text"]
    out.append(f"\n## {g} ({len(sel)} papers with full text)\n")
    for fld in ("models", "datasets", "xai_methods", "metrics", "attacks_used", "defence_studied"):
        c = Counter()
        for r in sel:
            for x in set(norm(i) for i in split(r[fld])): c[x] += 1
        w = csv.writer(open(f"summary/{g}_{fld}.csv", "w", newline=""))
        w.writerow([fld, "papers"]); w.writerows(c.most_common())
        out.append(f"**{fld}**: " + ", ".join(f"{k} ({v})" for k, v in c.most_common(14)) + "\n")
# sample sizes stated
out.append("\n## Image counts stated by papers (hand-verified rows)\n\n| paper | year | n_images |\n|---|---|---|\n")
for r in rows:
    if r["annotation"] == "manual" and r["n_images"] and r["category"] in CORE | {"prediction_attack", "prediction_defence", "prediction_attack_benchmark"}:
        out.append(f"| {r['title'][:70]} | {r['year']} | {r['n_images'][:90]} |\n")
# design flags
out.append("\n## Design flags (hand-annotated rows)\n")
for fld in ("compares_attacks", "compares_xai", "benchmark_style", "empirical", "theory"):
    c = Counter(r[fld].split(" ")[0] for r in rows if r["annotation"] == "manual" and r[fld]); out.append(f"- {fld}: {dict(c)}\n")
open("summary/tables.md", "w").write("".join(out)); print("".join(out)[:6000])
