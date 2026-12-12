# Project status - Phase 1 COMPLETE (2026-12-12, 22:40 IST)

No job is running on Modal or Colab; no timer is scheduled; nothing is using credits.

## Phase 1 (attacks x models x datasets, everything recorded): done on Modal
- Models: ResNet-50, DenseNet-121, EfficientNet-B0, ViT-B/16, VGG-16 (CIFAR-10 versions fine-tuned from ImageNet weights, 224x224 input).
- Datasets: ImageNet (776 images all five models classify correctly) and CIFAR-10 (common-correct images).
- Images per model: 100 per dataset with the cheap explainers (Grad-CAM, Grad-CAM mid, CAM, saliency, Integrated Gradients, LRP where supported);
  LIME + SHAP on 20 ImageNet and 10 CIFAR-10 images.
- Attacks: noise control, FGSM, BIM, PGD (random start), JSMA, latent PGD, AutoAttack (eps 8/255 and 4/255), adversarial patch (5%, 10%),
  explanation-targeted attack, plus epsilon sweeps (1, 2, 4, 16 /255) for FGSM, BIM, PGD, latent.
- 2980 shards = 5 models x 596 (ImageNet cheap 280, CIFAR-10 cheap 280, ImageNet LIME/SHAP 24, CIFAR-10 LIME/SHAP 12).
- Pipeline result: `pass N=50 done`, `pass N=100 done`, 9.05 GPU-hours summed over stages (about 8-10 dollars all-in, estimate; the Modal dashboard has the real figure).

## Where everything is
| Data | Location |
|---|---|
| Run 3 (this, final): 2980 shards, all verified present (exact counts per model/dataset/stage; 25 random shards downloaded and opened) | Hugging Face `arulkumarann/adversarial-xai-data` (private) `phase1_run3/`; second copy on the Modal volume `advxai-data` (`/data/run3/<model>/`) |
| Run 2 (Colab, 596 shards) and Run 1 (Colab, 436 files) | Hugging Face `phase1_run2/`, `phase1_run1/`; local container copies |
| Phase 0 survey corpus (PDFs/text) | Hugging Face `phase0_literature/` |
| Code, survey tables, status files | GitHub `adversarial-xai-benchmark-v2` |

## Known gaps (small)
1. Provenance files are not yet in Hugging Face: the five models overwrote one shared `manifest.jsonl`, so only one survived there; per-model
   manifests, run_info, the CIFAR-10 image selection, the CIFAR-10 fine-tune accuracies and the five CIFAR-10 checkpoints are on the Modal volume only.
   Fix is written (`export_extras`, action `export` in `phase1/modal_app.py`) but needs ONE redeploy from the laptop:
   `git pull` then `python -m modal deploy phase1/modal_app.py`; then call the endpoint action `export`.
2. Result tables for run 3 are not generated yet (`phase1/summarise.py` on the stored shards).
3. The MDPI paper from the meeting notes is unread (needs the PDF).

## Next
- Close gap 1, then generate result tables for all 10 model x dataset combinations.
- Phase 2 (metrics study: Deletion/Insertion, localisation, displacement, affected vs unaffected) and Phase 3 (defences + Recovery Score) when told to.
