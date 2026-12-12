# Project status - checkpoint 2026-12-12 05:20

## What exists and where
| Item | State | Where |
|---|---|---|
| Phase 0 literature survey (354 papers, 288 full texts, 165 hand-annotated) | done | GitHub `literature/`; corpus (PDFs/text) in container + Drive |
| Phase 1 code (5 models, 11 attacks + sweeps, 6 explainers + LIME/SHAP, resumable recorder) | done, pilot-tested | GitHub `advxai/`, `phase1/` |
| Phase 1 data: ImageNet, 50 images, ResNet-50 / DenseNet-121 / EfficientNet-B0, 27 attack settings, all cheap explainers | done, checksum-verified (3 x 140 shards, 1.2 GB) | container `/home/user/phase1_data`; Drive (copied 2026-12-11 evening) |
| Result tables for those three models | done | GitHub `phase1/results_n50/` |
| ViT-B/16, VGG-16, CIFAR-10 (all models), LIME/SHAP | **NOT done: lost** when the Colab sessions ended overnight | - |

## What happened
The overnight run was cut off at about 21:20 on 2026-12-11: the working session went idle, the container restarted, and both Colab
sessions (GPU run and Drive session) were gone. Nothing was recoverable from the Colab machine. No Colab session is running now.

## To do (in order)
1. Start a new Colab T4 session; run `phase1/overnight.sh` with the three finished ImageNet models skipped (restore their shards
   or recompute, ~25 min). Re-run needed: ViT-B/16, VGG-16 (ImageNet), then CIFAR-10 fine-tune + all five models, then LIME/SHAP.
2. Keep the session alive and pull each finished model (`phase1/tools/autopull.py`); do NOT leave the working session idle.
3. Re-approve Drive once, then `phase1/tools/drive_sync.py` to copy `phase1_data/` and the corpus.
4. Extend images: ImageNet and CIFAR-10 to 250 per model, LIME/SHAP to 30 (ImageNet) / 10 (CIFAR-10) (`phase1/extend.sh`).
5. Fix in code: make `overnight.sh` take the model list as a variable; add a time-boxed status checker.
6. Phase 2 (metrics): after step 1-4, test Deletion/Insertion, localisation and displacement metrics on the stored data.
7. Open items for you: the MDPI paper (give the PDF), patch-attack choice confirmed (adversarial patch), Phase 2/3 sizing.
