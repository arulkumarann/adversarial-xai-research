"""Resolve arXiv ids (title search), download open-access PDFs, convert to text. Resumable; writes sources.json.
No browser spoofing: sites that refuse programmatic access are recorded as 'blocked'."""
import csv, json, os, re, subprocess, time, urllib.parse, xml.etree.ElementTree as ET
import requests
csv.field_size_limit(10**9)
CORPUS = os.environ.get("CORPUS", "/home/user/corpus"); os.makedirs(CORPUS + "/pdf", exist_ok=True); os.makedirs(CORPUS + "/txt", exist_ok=True)
rows = list(csv.DictReader(open("seeds/master_candidates.csv", encoding="utf-8")))
STATE = "sources.json"
state = json.load(open(STATE)) if os.path.exists(STATE) else {}
def norm(t): return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
def sim(a, b):
    A, B = set(norm(a).split()), set(norm(b).split())
    return len(A & B) / max(len(A | B), 1)
UA = {"User-Agent": "adv-xai-literature-survey/1.0 (academic literature review script)"}
def arxiv_lookup(title):
    q = re.sub(r"[^A-Za-z0-9 ]+", " ", title)
    q = " ".join(q.split()[:14])
    url = "https://export.arxiv.org/api/query?search_query=" + urllib.parse.quote('ti:"' + q + '"') + "&max_results=3"
    for k in range(3):
        try:
            r = requests.get(url, timeout=60, headers=UA)
            if r.status_code == 200:
                root = ET.fromstring(r.text); ns = {"a": "http://www.w3.org/2005/Atom"}
                best = None
                for e in root.findall("a:entry", ns):
                    t = " ".join((e.find("a:title", ns).text or "").split())
                    s = sim(t, title)
                    if best is None or s > best[0]: best = (s, t, e.find("a:id", ns).text.split("/abs/")[-1])
                return best
        except Exception: pass
        time.sleep(5)
    return None
def fetch_pdf(url, dest):
    try:
        r = requests.get(url, timeout=120, headers=UA, allow_redirects=True)
    except Exception as e:
        return "error:" + type(e).__name__
    if r.status_code != 200: return "http%d" % r.status_code
    if not r.content[:5] == b"%PDF-": return "notpdf"
    open(dest, "wb").write(r.content); return "ok"
last_save = time.time()
for i, r in enumerate(rows):
    key = norm(r["title"])[:80]
    st = state.setdefault(key, dict(title=r["title"], year=r["year"], arxiv=r["arxiv"], status="", via=""))
    if st["status"] in ("ok", "blocked", "no_open_pdf"): continue
    aid = st["arxiv"] or r["arxiv"]
    if not aid and r["sources"] != "extra":
        b = arxiv_lookup(r["title"]); time.sleep(3.2)
        if b and b[0] >= 0.8: aid = re.sub(r"v\d+$", "", b[2]); st["arxiv_match"] = [round(b[0], 2), b[1]]
    st["arxiv"] = aid
    pdf = f"{CORPUS}/pdf/{aid.replace('/', '_')}.pdf" if aid else f"{CORPUS}/pdf/oa_{i:04d}.pdf"
    got = ""
    if aid:
        got = fetch_pdf(f"https://arxiv.org/pdf/{aid}", pdf); st["via"] = "arxiv"; time.sleep(3.2)
    if got != "ok" and r["pdf"]:
        got2 = fetch_pdf(r["pdf"], pdf); st["via"] = "openalex_oa_pdf:" + re.sub(r"https?://([^/]+)/.*", r"\1", r["pdf"]); got = got2 if got2 == "ok" else (got or got2)
    if got == "ok":
        txt = pdf.replace("/pdf/", "/txt/").replace(".pdf", ".txt")
        subprocess.run(["pdftotext", "-layout", pdf, txt], capture_output=True)
        st["status"] = "ok"; st["pdf"] = pdf; st["txt"] = txt; st["chars"] = os.path.getsize(txt) if os.path.exists(txt) else 0
    else:
        st["status"] = "blocked" if (got.startswith("http4") or got == "notpdf") else ("no_open_pdf" if not aid and not r["pdf"] else "error")
        st["detail"] = got
    if time.time() - last_save > 30 or i == len(rows) - 1:
        json.dump(state, open(STATE, "w"), indent=1); last_save = time.time()
        print(i, len(rows), sum(1 for s in state.values() if s["status"] == "ok"), "ok", flush=True)
json.dump(state, open(STATE, "w"), indent=1)
from collections import Counter
print(Counter(s["status"] for s in state.values()))
