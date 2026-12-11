"""Parse the curated AdvXAI paper list (hbaniecki/adversarial-explainable-ai README) into a seed CSV.
Usage: python 01_parse_seed_list.py <path to README.md> <out.csv>"""
import re, sys, csv
src, out = sys.argv[1], sys.argv[2]
lines = open(src, encoding="utf-8").read().splitlines()
section = ""
rows = []
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("## ") or ln.startswith("### "):
        section = ln.lstrip("# ").strip()
    m = re.match(r"^\* \[(.+?)\]\((.+?)\)\s*$", ln) or re.match(r"^\* \[(.+?)\]\((.+?)\)", ln)
    if m and not ln.startswith("* [!["):
        title, url = m.group(1).strip(), m.group(2).strip()
        authors = venue = year = ""
        # look ahead for <summary> block
        for j in range(i + 1, min(i + 8, len(lines))):
            if "<summary>" in lines[j]:
                k = j
                while k < len(lines) and "</summary>" not in lines[k] and k < j + 4:
                    k += 1
                blk = " ".join(lines[j:k + 1])
                blk = re.sub(r"<[^>]+>", " ", blk)
                blk = re.sub(r"\s+", " ", blk).strip()
                ym = re.search(r"(19|20)\d{2}\s*$", blk)
                year = ym.group(0) if ym else ""
                authors = blk.split("  ")[0]
                # venue = text between the authors and the year (heuristic)
                mm = re.match(r"^(.*?\.)\s+(.*?),?\s*((?:19|20)\d{2})\s*$", blk)
                if mm:
                    authors, venue = mm.group(1).strip(), mm.group(2).strip()
                break
        rows.append(dict(seed_section=section, title=title, url=url, authors=authors, venue=venue, year=year))
    i += 1
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["seed_section", "title", "url", "authors", "venue", "year"])
    w.writeheader(); w.writerows(rows)
print(len(rows), "entries ->", out)
from collections import Counter
print(Counter(r["seed_section"] for r in rows))
