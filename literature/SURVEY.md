# Phase 0: literature survey - adversarial attacks, defences and evaluation for explainable AI

All counts below come from `papers.csv` (354 papers). Method and limits are stated first because they bound every claim.

## 1. Method and limits
- **Seeds:** the survey list `hbaniecki/adversarial-explainable-ai` (113 entries), the Baniecki & Biecek survey (arXiv 2306.06123, read in full), Viering et al. (read in full).
- **Expansion:** OpenAlex keyword searches (30 queries) and papers citing 13 core works, 9,029 raw hits, filtered by topic rules and then by hand (title review), plus about 75 named foundation papers (attacks, defences, explanation methods, metrics, architectures). The master list has 356 rows (354 after merging duplicates).
- **Full text read by the extraction pipeline:** 288 papers (arXiv PDFs). Abstract-only: 40. Metadata only: 26 (publisher sites that block programmatic access: ACM, IEEE, ScienceDirect; MDPI returned "Access Denied" and was not worked around).
- **Annotation depth:** 165 rows are **hand-annotated** (`annotation = manual`), 123 are **automatic keyword detection on the experiment section** (`auto`), 66 are metadata/abstract only. Auto rows are good for "which models/datasets/methods appear" but not for fine claims; they are labelled and should be treated as drafts.
- **Not read:** the MDPI paper in the meeting notes (2624-800X/6/4/132); its content is unknown to this survey. Paywalled papers appear as metadata rows.
- Evidence snippets behind every automatic cell are in `extracted/digests.jsonl`; every download and failure is in `sources.json`.

## 2. Taxonomy used (column `category`)
attack_on_explanation (input perturbation, model manipulation, backdoor, poisoning, black-box search) | defence_expl (training-time regularisation, smoothing/aggregation, certified, detection) | explanation_evaluation_metric | prediction_attack / prediction_defence (foundations) | explanation_method | toolkit | survey | fairness_related | other_related.

## 3. What other papers use (image-domain papers with full text; see `summary/tables.md`)
| | attacks on explanations (33) | defences of explanations (45) | evaluation / robustness studies (50) |
|---|---|---|---|
| Models | ResNet 15, VGG ~18, Inception 5, DenseNet 5, ViT/DeiT/Swin 3-4, MobileNet 3 | ResNet 29, VGG 14, ViT 5, EfficientNet 4, DenseNet 3 | ResNet 30, VGG 16, DenseNet 6, ViT 3 |
| Datasets | ImageNet 22, CIFAR-10 17, MNIST 6 | CIFAR-10 25, ImageNet 24, MNIST 21 | ImageNet 35, MNIST 18, CIFAR-10 18 |
| Explainers | Grad-CAM 17, LRP 10, CAM 6, gradient/IG/DeepLIFT ~5 each | SmoothGrad 25, gradient 18, IG 17, Grad-CAM 15, LRP 12 | Grad-CAM 24, gradient 20, SmoothGrad 18, LIME 18, IG 14 |
| Metrics | SSIM, MSE, IoU, AOPC, Spearman, top-k, centre of mass | Spearman, Kendall, top-k, SSIM, stability/Lipschitz | randomisation tests, Spearman, Pearson, AOPC, deletion/insertion, pointing game |

Take-aways:
- **ImageNet + CIFAR-10 is the standard pair**, with ResNet/VGG as the most common models. DenseNet appears in about 5 attack papers (Subramanya, Heo, Dombrowski, Zhang). **ViT appears in only 3-4 attack papers**, mostly for concept/VLM or patch work, so a systematic ViT study is a real gap (the survey names transformers as an open direction). EfficientNet appears essentially only in defence/evaluation papers.
- **Explainers are mostly gradient-based** (Grad-CAM, LRP, IG, saliency). LIME/SHAP are common in tabular work but rare for image attacks.
- **Most attack papers introduce one attack and compare it to a random-noise baseline**; few compare several standard prediction attacks on the same images.

## 4. Images per experiment, as stated in the papers
Examples (hand-verified): Ghorbani 2019: 512 correctly classified ImageNet images; Zhang (ADV2): 1,000; Wang (smoothed geometry): 500 (CIFAR-10, Flower) and 1,000 (ImageNet); Heo: 10,000 for the fooling success rate; Subramanya, Viering: 50,000 validation images (cheap evaluations); Xie (randomisation defence): 5,000; Square Attack: 1,000; Gan et al.: 10 samples per MeTFA estimate; Feature Attribution Stability Suite (2026): up to 70,000 images over 240 settings; Evaluating attribution in the image domain: 256 images; How explainable are robust CNNs: 2,000 images x 9 methods x 12 CNNs; Wickstrom (metric manipulation): 100. **A typical range is 100-1,000 images for explanation experiments and 1,000-50,000 for cheap prediction-attack checks.** Full table: `summary/tables.md`.

## 5. Closest to our setting
- *Impact of Adversarial Attacks on Deep Learning Model Explainability* (2412.11119): FGSM and BIM vs Grad-CAM, SmoothGrad, LIME; IoU. Two attacks, ImageNet.
- *Feature Attribution Stability Suite* (2604.02532, 2026): ViT/ResNet/ConvNeXt/DenseNet x ImageNet/CIFAR-10/COCO x 4 methods x 5 perturbation types; not about standard adversarial attacks.
- *How explainable are adversarially-robust CNNs?* (2205.13042): 12 CNNs, 9 methods, 2,000 images; studies robust training, not attacks on a standard model.
- *Evaluating feature attribution methods in the image domain* (2202.12270): compares methods with faithfulness metrics; no attacks.
- *SAFARI* (2208.09418): black-box worst-case explanation robustness, many explainers.
- *Anatomy of adversarial attacks: concept-based dissection* (2403.16782): BIM, PGD, C&W, patch effect on concepts.
- Toolkits: Quantus (27 metrics: faithfulness 9, robustness 4, localisation 6, complexity 3, axiomatic 3, randomisation 2; its robustness metrics assume the prediction does not change); OpenXAI (tabular only in its first release); Captum (2 metrics).
Among the papers read, **none runs a broad set of standard prediction attacks (including AutoAttack and patch) over several architectures (CNN and ViT) and several explainers, and then measures defence and recovery.** This is a statement about the 288 full texts read, not a proof of absence.

## 6. Gaps relevant to the planned contribution
1. **Attack coverage:** typical papers use one attack against a noise baseline; patch attacks and AutoAttack are rarely used against explanations.
2. **Architectures:** ViT/EfficientNet are almost absent from explanation-attack studies.
3. **Defences:** the explanation-defence literature is dominated by training-time regularisation, smoothing/aggregation and certification; input-side purification followed by an explanation-recovery measurement is rare (Heat and Blur, Rieger and Hansen aggregation, and ADV2's preprocessing analysis are partial exceptions).
4. **Metrics:** displacement is covered by centre-of-mass (Ghorbani 2019), top-k intersection, rank correlation, SSIM/MSE (Dombrowski 2019), IoU/EMD (VLM paper 2026). A new metric must go beyond these: noise calibration, attack-aware normalisation and a recovery ceiling are not present in the rows read.
5. **Metric reliability:** Wickstrom et al. (2024) show metric hyper-parameters can steer rankings; Quantus notes parameter sensitivity. A new metric must be hyper-parameter-light.
6. **Reproducibility:** the survey states there is no open benchmark of attacks and defences for explanations (software gap).

## 7. Implications for Phase 1
- Models: DenseNet-121, ResNet-50, EfficientNet-B0, ViT-B/16 as planned, plus VGG-16 (the most common model in the literature, an anchor for comparison).
- Datasets: ImageNet (primary) and CIFAR-10 (secondary), as in most papers.
- Attacks: keep the generic five; add PGD with random start, AutoAttack, adversarial patch, one explanation-targeted attack (Ghorbani/Dombrowski-style) as the intentional upper bound.
- Sample size: papers use 100-1,000 images for explanation experiments; plan 250 images (cheap explainers) and 50 (LIME/SHAP) per model first, extendable to the 776 images all models classify correctly.
