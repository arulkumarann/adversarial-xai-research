# Project status (updated by the working sessions)

## Storage state
- GitHub branch `adversarial-xai-benchmark-v2`: code, small results (CSV/JSON), manifests, the literature survey. Pushed after each step.
- Google Drive (`My Drive/adversarial-xai-research/`): folders exist; **new copies are PENDING**. A Drive mount needs one approval
  click per Colab session, and the unattended vault session expired. Needed in the morning: mount Drive in a Colab session and copy
  `phase1_data/` (shards, ~GBs) and `literature/corpus` (PDFs/text, not in git) into it.
- Big Phase 1 data: written on the Colab VM (`/content/phase1_out`), pulled every few minutes into the working container
  (`/home/user/phase1_data`) with SHA-256 verification against `manifest.jsonl`. The working container is temporary.

## Phase log
- **Phase 0 (literature survey): done.** `literature/SURVEY.md`, `papers.csv` (354 papers: 288 full texts, 165 hand-annotated), `papers.html`.
  Not read: the MDPI paper from the meeting notes (publisher refuses programmatic access) and paywalled papers (ACM/IEEE/ScienceDirect).
- **Phase 1 (attacks x models x datasets, recorded): running on Colab.** Code in `advxai/` (zoo, attacks2, explain2, data2, record) and `phase1/`.
  Stages in `phase1/overnight.sh` (breadth first): A ImageNet cheap N=50 -> C CIFAR-10 fine-tune + cheap N=50 -> B ImageNet LIME/SHAP N=10 ->
  A2/C2/A3 extensions (N=100, 250). Resumable: re-run the script on a new Colab session to continue.
