# Project status - STOPPED checkpoint 2026-12-12 09:45 (resume only when told to)

No Colab session is running, no timer is scheduled, no compute units are being used.

## What exists, and where it is backed up
| Item | State | Backups |
|---|---|---|
| Phase 0 literature survey (354 papers, 288 full texts, 165 hand-annotated) | done | GitHub `literature/`; PDFs + text in Hugging Face `phase0_literature/` (576 files) |
| Phase 1 code (5 models, 11 attacks + sweeps, 6 explainers + LIME/SHAP, resumable recorder, sync tools) | done, tested | GitHub `advxai/`, `phase1/` |
| Run 1 data (ImageNet, 50 imgs, ResNet-50 / DenseNet-121 / EfficientNet-B0; the ViT/VGG part was lost) | done | container `/home/user/phase1_data`; Hugging Face `phase1_run1/` (436 files); tables in `phase1/results_n50/` |
| **Run 2 data** (ImageNet, 50 imgs, 27 attack settings, all cheap explainers): ResNet-50 140/140, DenseNet-121 140/140, EfficientNet-B0 140/140, ViT-B/16 140/140, **VGG-16 36/140 (partial)** | 596 shards, every SHA-256 verified | container `/home/user/phase1_data_run2`; Hugging Face `phase1_run2/` (596 shards, 0 missing, checked against the manifest) |
| Run 2 logs, run info, stage markers | saved | `phase1/runlog/run2/` (GitHub) and Hugging Face `phase1_run2/_extras/` |
| Run 2 result tables | NOT generated yet (run `phase1/summarise.py` on the run 2 data) | - |

Hugging Face dataset: `arulkumarann/adversarial-xai-data` (private). Google Drive is not used (decision 2026-12-12).

## NOT done yet
- ImageNet VGG-16 (104 of 140 shards), CIFAR-10 fine-tuning and all CIFAR-10 runs, LIME/SHAP (expensive tier),
  and the extensions to 250 images (stages C, B, A2, C2, A3, C3, B2, BC in `phase1/overnight.sh` and `phase1/extend.sh`).
- Phase 2 (metrics study) and Phase 3 (defences + Recovery Score).

## How to resume (when told to)
1. New Colab T4 session; clone the repo branch `adversarial-xai-benchmark-v2`; install requirements.
2. Restore the finished shards onto the VM so they are skipped: from Hugging Face `phase1_run2/` (or the container copy). A small restore
   script is still to be written; without it the finished part is simply recomputed (about 1 hour of GPU).
3. Run `phase1/overnight.sh` (resumable) and the extension `phase1/extend.sh`.
4. Restart the 5-minute checkpoint (`phase1/tools/tick.py`, scheduled with a self-rescheduling timer) so every new shard is pulled,
   verified, uploaded to Hugging Face and the status pushed to GitHub.
5. Lessons learned: the working session must never be left idle with a run in progress; copy off the VM every 5 minutes, not per model.
