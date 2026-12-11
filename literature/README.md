# Phase 0: literature survey

Master table of papers on adversarial attacks, defences and evaluation for explainable AI (images first), with the models,
datasets, attacks, explanation methods and metrics each paper used, and whether it compared attacks / benchmarked / did
empirical work.

| File | What it is |
|---|---|
| `SURVEY.md` | the written survey: method and limits, what others use, sample sizes, closest work, gaps, implications for Phase 1 |
| `papers.csv` | one row per paper (354). `annotation` says `manual` (hand-reviewed), `auto` (keyword detection), or metadata/abstract only |
| `papers.html` | the same table with a text filter (open in a browser) |
| `summary/tables.md`, `summary/*.csv` | frequency tables (models, datasets, explainers, metrics, attacks, defences) per paper group |
| `sources.json` | every paper's download status (ok / blocked / no open PDF) and source |
| `extracted/digests.jsonl` | per-paper automatic extraction with the text snippets each detection is based on |
| `annotations/ann_*.py` | the hand annotations (override the automatic fields) |
| `seeds/` | raw candidate lists (OpenAlex results, the survey list parse, master list) |
| `scripts/` | the pipeline: 01 parse seed list, 02 OpenAlex expand, 03 triage, 04 master list, 05 fetch PDFs, 06 extract, 07 merge, 08 summarise |

Not read: the MDPI paper from the meeting notes (the publisher refuses programmatic access); paywalled papers (ACM, IEEE,
ScienceDirect) appear as metadata rows. Full-text PDFs and text are not committed (kept in the working corpus and the Drive backup).

Rebuild the table: `python scripts/07_merge_annotations.py && python scripts/08_summarise.py`
