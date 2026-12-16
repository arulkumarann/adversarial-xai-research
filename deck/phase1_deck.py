"""Build deck/Adversarial_XAI_Phase1_deck.pptx  (same design system as the earlier deck: deck/lib.py).   python -m deck.phase1_deck"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from .content_static import S
from .lib import *  # noqa
from .lib import _runs  # noqa

OUT = Path("deck/Adversarial_XAI_Phase1_deck.pptx"); R = Path("phase1/results_run3"); FIG = Path("deck/_fig")
M = ["densenet121", "resnet50", "efficientnet_b0", "vit_b_16", "vgg16"]
MS = ["DenseNet", "ResNet", "EffNet", "ViT", "VGG"]
a = pd.read_csv(R / "attack_summary.csv"); s = pd.read_csv(R / "explanation_similarity.csv"); e = pd.read_csv(R / "expensive_similarity.csv")
MP = json.loads((R / "metric_preview.json").read_text()) if (R / "metric_preview.json").exists() else None
ATT = [("noise_8", "Random noise (control)"), ("fgsm_8", "FGSM"), ("bim_8", "BIM"), ("pgd_8", "PGD"), ("jsma", "JSMA"), ("latent_8", "Latent-feature PGD"),
       ("aa_8", "AutoAttack ε=8/255"), ("aa_4", "AutoAttack ε=4/255"), ("patch_5", "Patch (5% area)"), ("patch_10", "Patch (10% area)"), ("expl_8", "Explanation-targeted")]
KICK = {1: "01  |  Project", 2: "02  |  Literature survey", 3: "03  |  What was run", 4: "04  |  Results", 5: "05  |  New metrics", 6: "06  |  Novelty and next steps"}
N_NOTE = "100 images per dataset (the same images for every attack and model); LIME and SHAP use 20 (ImageNet) and 10 (CIFAR-10) images."

def shade(v, lo, hi, dark_low=True):
    """Grey level: darker = more damage."""
    t = (v - lo) / max(hi - lo, 1e-9); t = min(max(t, 0), 1)
    if not dark_low: t = 1 - t
    g = int(0xF6 - (1 - t) * (0xF6 - 0xA8)) if False else int(0xA8 + t * (0xF6 - 0xA8))
    return f"{g:02X}{g:02X}{g:02X}"

def heat_table(sl, x, y, w, labels, data, fmt="{:.2f}", lo=0.0, hi=1.0, size=13, row_h=0.37, first="Attack", dark_low=True, col_w=None):
    rows = [[first] + MS] + [[l] + [("n/a" if np.isnan(v) else fmt.format(v)) for v in d] for l, d in zip(labels, data)]
    gf = table(sl, x, y, w, rows, col_w=col_w or [2.6] + [1] * 5, size=size, row_h=row_h, align=["l"] + ["c"] * 5, bold_first_col=True)
    for r, d in enumerate(data, start=1):
        for c, v in enumerate(d, start=1):
            if not np.isnan(v):
                cell = gf.table.cell(r, c); cell.fill.solid(); cell.fill.fore_color.rgb = rgb(shade(v, lo, hi, dark_low))
    return gf

def piv(df, ds, col, **f):
    x = df[df.dataset == ds]
    for k, v in f.items(): x = x[x[k] == v]
    p = x.pivot_table(index="attack", columns="model", values=col)
    return np.array([[p.loc[at, m] if at in p.index and m in p.columns else np.nan for m in M] for at, _ in ATT])

def note(sl, text, y=6.68): tb(sl, MX, y, CW, 0.3, text, size=11, italic=True, color=G3, after=0)

def side_text(sl, paras, x=9.1, y=1.95, size=15, after=10):
    tb(sl, x, y, W - MX - x, 4.7, paras, size=size, color=G1, line=1.1, after=after)

def stat(sl, x, y, big, small, w=2.7):
    tb(sl, x, y, w, 0.9, big, size=44, bold=True, after=0); tb(sl, x, y + 0.95, w, 0.7, small, size=14, color=G2, after=0, line=1.05)

# ===================================================================== slides
def title(prs):
    sl = blank(prs)
    tb(sl, MX, 1.35, 7.6, 0.3, "RESEARCH PROGRESS  |  DECEMBER 2026", size=12, color=G3, after=0)
    tb(sl, MX, 1.85, 7.6, 2.2, "Do explanations survive adversarial attacks?", size=46, bold=True, line=0.98, after=0)
    tb(sl, MX, 4.25, 7.0, 1.4, "Phase 1 benchmark: 5 models, 2 datasets, 27 attack settings and 8 explanation methods, a literature survey, "
       "and a calibrated metric proposal", size=18, color=G2, line=1.12, after=0)
    tb(sl, MX, 6.35, 7.6, 0.6, ["Adversarial attacks on XAI: from an image-classification perspective", "Code: branch adversarial-xai-benchmark-v2  |  Data: Hugging Face arulkumarann/adversarial-xai-data"], size=13, color=G4, after=2)
    pic(sl, FIG / "hero.png", 8.55, 0.9, w=4.05, h=5.7)
    notes(sl, "Overview: what was run in Phase 1, the numbers, how the literature looks, and the metric we propose to add.")

def agenda(prs):
    sl = S(prs, "Agenda", "What this deck covers")
    items = [("01", "Project", "Goal, phases, scope"), ("02", "Literature survey", "354 papers; what others do; the gap"),
             ("03", "What was run", "Models, datasets, attacks, explainers, pipeline"), ("04", "Results", "Tables, curves, examples, findings"),
             ("05", "New metrics", "Candidates, the calibrated metric, preview on our data"), ("06", "Novelty and next steps", "What is new, roadmap")]
    for i, (n, t, d) in enumerate(items):
        col, row = divmod(i, 3); x, y = MX + col * 6.1, 2.25 + row * 1.45
        tb(sl, x, y, 0.9, 0.7, n, size=34, color=G5, after=0); tb(sl, x + 1.0, y + 0.02, 4.9, 0.4, t, size=22, bold=True, after=0); tb(sl, x + 1.0, y + 0.47, 4.9, 0.6, d, size=15, color=G3, after=0)

def project(prs):
    sl = S(prs, KICK[1], "Goal: measure how attacks distort explanations, then recover them")
    tb(sl, MX, 1.9, 5.3, 0.4, "Research question", size=18, bold=True, after=4)
    tb(sl, MX, 2.35, 5.3, 1.6, "When an adversarial attack changes an image, how much do the explanations (heat-maps) of an image classifier change, "
       "does it depend on the model, the attack and the explainer, and can a defence bring the explanation back?", size=15, color=G1, line=1.12, after=0)
    bullets(sl, MX, 4.15, 5.3, 2.6, ["Models: DenseNet-121, ResNet-50, EfficientNet-B0, ViT-B/16, VGG-16", "Data: ImageNet sample and CIFAR-10",
            "Everything is run on everything and every number is stored, so new metrics can be computed later without re-running"], size=14, after=6)
    ph = [("Phase 0", "Literature survey table of all papers", "Done"), ("Phase 1", "Run all attacks on all models and datasets; record every curve and number", "Done"),
          ("Phase 2", "Metric exploration: Deletion/Insertion AUC, localisation, displacement, affected vs non-affected", "Next"),
          ("Phase 3", "Defences and the Recovery Score", "Planned")]
    for i, (p, d, st) in enumerate(ph):
        y = 1.95 + i * 1.18; card(sl, 6.6, y, 6.0, 1.02, fill=G7)
        tb(sl, 6.8, y + 0.12, 1.3, 0.35, p, size=17, bold=True, after=0); tb(sl, 6.8, y + 0.5, 4.3, 0.5, d, size=12.5, color=G2, line=1.0, after=0)
        tb(sl, 11.2, y + 0.12, 1.2, 0.35, st, size=14, bold=(st == "Done"), color=INK if st == "Done" else G3, align="r", after=0)

def scope(prs):
    sl = S(prs, KICK[1], "Phase 1 at a glance")
    st = [("5", "models: 4 CNNs and 1 transformer"), ("2", "datasets: ImageNet and CIFAR-10"), ("27", "attack settings (11 main, plus ε sweeps)"),
          ("8", "explanation variants incl. LIME and SHAP"), ("100", "images per dataset, shared by all runs"), ("2,980", "result shards stored and verified")]
    for i, (b, t) in enumerate(st):
        col, row = i % 3, i // 3; stat(sl, MX + col * 4.1, 2.1 + row * 2.2, b, t, w=3.7)
    tb(sl, MX, 6.35, CW, 0.5, "About 9 GPU-hours on Modal in total. Data: Hugging Face (arulkumarann/adversarial-xai-data, phase1_run3). Code, tables and logs: GitHub branch adversarial-xai-benchmark-v2.", size=12, italic=True, color=G3, after=0)

# ---- literature
def lit_method(prs):
    sl = S(prs, KICK[2], "354 papers were collected, 288 read in full and 165 hand-annotated")
    rows = [["Category", "Papers"], ["Defence of explanations", "70"], ["Attack on explanations", "69"], ["Explanation evaluation metric", "62"], ["Other related", "47"],
            ["Explanation methods / toolkits / surveys", "32"], ["Defence by detection with explanations", "16"], ["Prediction attacks and defences (foundations)", "21"], ["Fairness, other", "37"]]
    table(sl, MX, 1.95, 6.2, rows, col_w=[4.6, 1.1], size=14, row_h=0.46, align=["l", "c"])
    bullets(sl, 7.6, 1.95, 5.0, 4.6, ["**Seeds:** the survey list hbaniecki/adversarial-explainable-ai (113 entries) and two surveys read in full",
            "**Expansion:** 30 OpenAlex queries, 9,029 raw hits, filtered by topic rules and by hand, plus about 75 foundation papers",
            "**Depth:** 288 full texts, 40 abstract-only, 26 metadata-only; 165 rows hand-annotated, 123 keyword-detected",
            "**Table columns:** attacks, models, datasets, explainers, metrics, defences, images, benchmarking style, key finding"], size=14, after=8)
    note(sl, "Counts come from literature/papers.csv. The MDPI paper from the meeting notes could not be downloaded and is not covered.")

def lit_usage(prs):
    sl = S(prs, KICK[2], "Most work uses ResNet or VGG on ImageNet with Grad-CAM, gradient methods and 100 to 1,000 images")
    rows = [["", "Attacks on explanations (33)", "Defences of explanations (45)", "Evaluation studies (50)"],
            ["Models", "VGG ~18, ResNet 15, Inception 5, DenseNet 5, ViT/DeiT/Swin 3-4", "ResNet 29, VGG 14, ViT 5, EfficientNet 4, DenseNet 3", "ResNet 30, VGG 16, DenseNet 6, ViT 3"],
            ["Datasets", "ImageNet 22, CIFAR-10 17, MNIST 6", "CIFAR-10 25, ImageNet 24, MNIST 21", "ImageNet 35, MNIST 18, CIFAR-10 18"],
            ["Explainers", "Grad-CAM 17, LRP 10, CAM 6, gradient/IG/DeepLIFT ~5", "SmoothGrad 25, gradient 18, IG 17, Grad-CAM 15, LRP 12", "Grad-CAM 24, gradient 20, SmoothGrad 18, LIME 18, IG 14"],
            ["Metrics", "SSIM, MSE, IoU, AOPC, Spearman, top-k, centre of mass", "Spearman, Kendall, top-k, SSIM, stability / Lipschitz", "Randomisation tests, Spearman, Pearson, AOPC, deletion/insertion"],
            ["Attacks used", "Model manipulation 8, PGD 7, FGSM 7, C&W 6", "PGD 23, FGSM 11, noise 11, AutoAttack 2", "Noise 12, PGD 11, FGSM 6, patch 2"]]
    table(sl, MX, 1.95, CW, rows, col_w=[1.3, 3.6, 3.6, 3.6], size=12.5, row_h=0.62, bold_first_col=True)
    tb(sl, MX, 6.0, CW, 0.7, "Typical sample size: 100 to 1,000 images for explanation experiments (for example 512 in Ghorbani 2019, 1,000 in Zhang, 100 in Wickstrom); 1,000 to 50,000 for cheap prediction-attack checks.", size=14, color=G1, after=0)
    note(sl, "Number of image-domain papers with full text in each group; counts are indicative (keyword detection plus hand annotation).")

LIT_COLS = ["Paper", "Year", "Attack / method", "Models", "Data", "Explainers", "Metrics", "Images"]
LIT_W = [2.0, 0.55, 2.4, 1.7, 1.45, 1.5, 1.7, 1.2]
LIT_ATT = [["Ghorbani et al. Interpretation of NNs is fragile", "2019", "Top-k, mass-center and targeted perturbation vs random sign noise", "SqueezeNet, small CNN", "ImageNet, CIFAR-10", "Gradient, IG, DeepLIFT", "Spearman, top-k, centre of mass", "512"],
           ["Dombrowski et al. Geometry is to blame", "2019", "Explanation-target attack (gradient descent on MSE to a target map)", "VGG-16 (ResNet-18, DenseNet-121)", "ImageNet, CIFAR-10", "Gradient, IG, LRP, Guided BP", "SSIM, PCC, MSE", "not stated"],
           ["Heo et al. Adversarial model manipulation", "2019", "Passive / active fine-tuning to fool explanations", "VGG-19, ResNet-50, DenseNet-121", "ImageNet", "LRP, Grad-CAM, gradient", "Fooling success rate, Spearman, AOPC", "10,000"],
           ["Viering et al. How to manipulate CNNs to lie", "2019", "Grad-CAM manipulation (flat, smiley, random, backdoor)", "VGG-16", "ImageNet", "Grad-CAM", "Accuracy, L1 map distance", "50,000"],
           ["Subramanya et al. Fooling network interpretation", "2019", "Interpretation-fooling adversarial patch vs standard patch", "VGG-19-BN (ResNet, DenseNet transfer)", "ImageNet, VOC", "Grad-CAM", "Success rate", "50,000"],
           ["Ehsani Oskouie et al. Universal perturbations", "2023", "Universal perturbation on interpretation (PGD-based)", "MobileNet, VGG", "ImageNet, CIFAR-10, MNIST", "Gradient, IG", "KL, stability", "1,000"],
           ["Vitrack Tamam et al. Foiling explanations", "2023", "AttaXAI (evolution strategy, black-box)", "VGG-16, MobileNet, Inception", "ImageNet, CIFAR-100", "Gradient, LRP, DeepLIFT", "MSE to target", "100 pairs"],
           ["Brown et al. Corgis for honeycomb", "2023", "Concept-targeted perturbation (PGD-style)", "InceptionV3, ResNet, ViT", "ImageNet, CUB", "TCAV, FFV", "Concept cosine, TCAV", "40 / set"]]
LIT_DEF = [["Wang et al. Smoothed geometry", "2020", "Softplus / smoothed geometry vs top-k attack", "ResNet", "ImageNet, CIFAR-10", "Gradient, IG, SmoothGrad", "Top-k, cosine, centre of mass", "500 - 1,000"],
           ["Chalasani et al. Concise explanations", "2020", "Adversarial training (PGD)", "CNNs", "MNIST, CIFAR-10", "IG, gradient", "Conciseness", "50,000"],
           ["Rieger and Hansen. Aggregating explanations", "2019", "Aggregation of several explainers vs manipulation", "VGG, ResNet, Inception", "ImageNet, MNIST", "LRP, SmoothGrad, IG, Grad-CAM", "MSE, Sensitivity-n", "1,000"],
           ["Lim et al. Locally smoothing perspective", "2021", "Local smoothing of the explanation", "ResNet-50", "ImageNet, CIFAR-10", "Gradient, Grad-CAM, DeepLIFT", "Deletion/insertion, Spearman", "4,000"],
           ["Fel et al. Verified perturbation analysis", "2023", "Verified (certified) perturbation analysis", "VGG, CNN", "MNIST, CIFAR-10, ImageNet", "Grad-CAM, RISE, SmoothGrad", "Deletion/insertion, stability", "500"],
           ["Anani et al. Pixel-level certified explanations", "2025", "Randomized smoothing for certified top-K pixels", "ResNet-50, ViT-B/16, VGG", "ImageNet", "LRP, RISE, Grad-CAM", "Certified top-K, pointing game", "100"],
           ["Joo et al. Local gradient alignment", "2023", "Gradient-alignment regulariser vs PGD and manipulation", "ResNet, VGG, LeNet", "CIFAR-10, ImageNet-100", "LRP, gradient, SmoothGrad", "Cosine, SSIM, top-k", "50 / strength"],
           ["Brama et al. Heat and Blur", "2020", "Blurring guided by saliency as a defence", "VGG", "ImageNet", "LRP, saliency", "Robust accuracy", "not stated"]]
LIT_EVAL = [["Nur et al. Impact of attacks on explainability", "2024", "FGSM, BIM", "(not stated)", "ImageNet", "Grad-CAM, SmoothGrad, LIME", "IoU", "not stated"],
            ["Subramaniakuppusamy et al. Stability suite", "2026", "Five perturbation types (no standard attacks)", "ViT, ResNet, ConvNeXt, DenseNet", "ImageNet, CIFAR-10, COCO", "Grad-CAM, IG, LIME, gradient", "Spearman, SSIM, IoU", "up to 70,000"],
            ["Nourelahi et al. Robust CNNs", "2022", "PGD-trained vs standard CNNs", "12 CNNs", "ImageNet", "9 methods", "Deletion/insertion, pointing game", "2,000"],
            ["Gevaert et al. Attribution in the image domain", "2024", "Adversarial patch for faithfulness tests", "ResNet", "ImageNet, CIFAR, MNIST", "7 methods", "Sensitivity-n, infidelity", "256"],
            ["Huang et al. SAFARI", "2023", "Black-box worst-case search (SMC + genetic)", "MobileNet, VGG, ResNet", "MNIST, CIFAR-10, ImageNet", "SHAP, LIME, Grad-CAM, LRP, IG", "MSE / SSIM distance", "not stated"],
            ["Mikriukov et al. Anatomy of attacks", "2024", "BIM, PGD, C&W, patch (concept-level)", "ResNet, VGG, MobileNet", "ImageNet", "Concept-based", "Concept cosine", "50 / class"],
            ["Hedstrom et al. Quantus", "2022", "Toolkit: 27 metrics in 6 families", "-", "ImageNet demo", "Gradient, IG", "Faithfulness 9, robustness 4, localisation 6 ...", "-"],
            ["Agarwal et al. OpenXAI", "2022", "Toolkit: 22 metrics (tabular only)", "-", "Adult, COMPAS, MNIST", "SHAP, LIME, IG ...", "Faithfulness, stability, fairness", "-"]]

def lit_table(prs, title, rows, note_txt):
    sl = S(prs, KICK[2], title, size=26)
    table(sl, MX - 0.3, 1.95, CW + 0.6, [LIT_COLS] + rows, col_w=LIT_W, size=10.5, row_h=0.52, head_h=0.36, align=["l", "c", "l", "l", "l", "l", "l", "c"], bold_first_col=False)
    note(sl, note_txt)

def lit_gap(prs):
    sl = S(prs, KICK[2], "The gap: nobody tests many standard attacks, architectures and explainers together, then measures recovery")
    rows = [["Dimension", "Typical in the literature (288 full texts read)", "This work"],
            ["Attacks per paper", "One new attack against a random-noise baseline", "11 attack families / settings on identical images, plus ε sweeps"],
            ["Standard attacks", "FGSM, PGD; AutoAttack and patch rare", "FGSM, BIM, PGD, JSMA, latent PGD, AutoAttack, patch, explanation-targeted"],
            ["Architectures", "ResNet, VGG; ViT in 3-4 attack papers; EfficientNet only in defence work", "DenseNet, ResNet, EfficientNet, ViT, VGG"],
            ["Explainers", "Mostly gradient methods; LIME/SHAP rare for images", "Grad-CAM (2 layers), CAM, saliency, IG, LRP, LIME, SHAP"],
            ["Metrics", "SSIM, Spearman, top-k, IoU, centre of mass; raw values", "Calibrated against noise and the explainer's own floor (proposed)"],
            ["Defence and recovery", "Mostly training-time regularisation; input-side recovery rare", "Recovery Score with a ceiling (Phase 3)"],
            ["Release", "No open benchmark of attacks and defences for explanations", "All 2,980 shards and code public"]]
    table(sl, MX, 1.95, CW, rows, col_w=[2.0, 5.0, 5.0], size=13, row_h=0.54, bold_first_col=True)
    note(sl, "A statement about the papers read, not proof that no such work exists.")

# ---- what was run
def setup(prs):
    sl = S(prs, KICK[3], "Five models and two datasets, every combination attacked and explained")
    rows = [["Model", "Type", "Explanation layer", "CAM available", "LRP"], ["DenseNet-121", "CNN, dense blocks", "last dense block", "yes", "no"], ["ResNet-50", "CNN, residual", "layer4", "yes", "yes"],
            ["EfficientNet-B0", "CNN, compound scaling", "last conv", "yes", "no"], ["ViT-B/16", "Transformer", "last encoder block", "no", "no"], ["VGG-16", "CNN, plain", "last conv", "no", "yes"]]
    table(sl, MX, 1.95, 7.4, rows, col_w=[2.0, 2.4, 2.0, 1.4, 0.8], size=13, row_h=0.46, align=["l", "l", "l", "c", "c"], bold_first_col=True)
    bullets(sl, MX, 5.0, 7.4, 1.8, ["ImageNet: pretrained torchvision weights; 776 of 1,000 sample images are correctly classified by all five models, 100 used", "CIFAR-10: models fine-tuned from ImageNet weights (2 epochs, 20,000 images, 224 x 224 input); 100 stratified test images correct for all five"], size=13, after=6)
    card(sl, 8.6, 1.95, 4.0, 4.6, fill=G7)
    tb(sl, 8.85, 2.15, 3.5, 0.4, "Why these choices", size=17, bold=True, after=0)
    bullets(sl, 8.85, 2.7, 3.55, 3.8, ["ResNet and VGG are the most common models in the literature (anchors for comparison)", "DenseNet and EfficientNet are rare in attack studies", "ViT is almost absent from explanation-attack studies", "Same images for every model: differences come from the model, not the sample"], size=13, after=6)

def attacks_slide(prs):
    sl = S(prs, KICK[3], "Eleven attack families and settings, plus ε sweeps from 1/255 to 16/255")
    rows = [["Attack", "Setting (main)", "What it does"], ["Random noise", "ε = 8/255", "Control: same budget, no optimisation"], ["FGSM", "ε = 8/255", "One gradient-sign step"],
            ["BIM / PGD", "ε = 8/255", "Iterative; PGD with random start"], ["JSMA", "single feature", "Changes the few most influential values"], ["Latent-feature PGD", "ε = 8/255", "PGD on an intermediate representation (LAFEAT-inspired)"],
            ["AutoAttack", "ε = 8/255, 4/255", "Ensemble of parameter-free attacks (torchattacks)"], ["Adversarial patch", "5% and 10% of the area", "Per-image visible patch"],
            ["Explanation-targeted", "ε = 8/255", "Pushes Grad-CAM away from the original while keeping the label (double back-propagation)"]]
    table(sl, MX, 1.95, CW, rows, col_w=[2.6, 2.6, 6.8], size=13.5, row_h=0.5, bold_first_col=True)
    tb(sl, MX, 6.55, CW, 0.4, "ε sweeps (1, 2, 4, 16/255) for FGSM, BIM, PGD and latent PGD give 27 settings in total. All attacks are our own PyTorch code except AutoAttack.", size=12, italic=True, color=G3, after=0)

def explainers_slide(prs):
    sl = S(prs, KICK[3], "Eight explanation variants; clean and attacked heat-maps are compared after normalisation")
    rows = [["Method", "Type", "Models"], ["Grad-CAM (last layer and mid layer)", "Gradient x activation", "all five"], ["CAM", "Class activation map", "DenseNet, ResNet, EfficientNet"],
            ["Saliency (|gradient|)", "Raw gradient", "all five"], ["Integrated Gradients", "Path attribution, 16 steps", "all five"], ["LRP (zennit)", "Relevance propagation", "ResNet, VGG"],
            ["LIME and SHAP", "Perturbation / sampling", "all five (fewer images)"]]
    table(sl, MX, 1.95, 7.2, rows, col_w=[3.2, 2.3, 2.3], size=13, row_h=0.5, bold_first_col=True)
    card(sl, 8.3, 1.95, 4.3, 4.65, fill=G7); tb(sl, 8.55, 2.15, 3.8, 0.4, "How two maps are compared", size=17, bold=True, after=0)
    bullets(sl, 8.55, 2.7, 3.8, 3.8, ["Maps resized to 224 x 224, absolute value (saliency) or positive part (IG, LRP), min-max scaled", "SSIM: structure of the map (1 = identical)", "Spearman: rank agreement of all pixels", "IoU of the top 20% pixels: agreement on where the evidence is", "Target: explain the original class (orig) or the class predicted on the attacked image (adv)"], size=13, after=6)
    note(sl, "On ResNet, DenseNet and EfficientNet the Grad-CAM and CAM maps are mathematically identical at the last layer, so CAM adds nothing there.")

def pipeline(prs):
    sl = S(prs, KICK[3], "Every attack and every heat-map is stored, so new metrics need no new attack runs")
    steps = ["Select images", "Attack (27 settings)", "Explain clean and attacked", "Store one .npz shard per attack", "Back up: HF, GitHub, Modal"]
    for i, t in enumerate(steps):
        x = MX + i * 2.45; box_text(sl, x, 2.1, 2.0, 1.0, t, size=14, fill=G7 if i % 2 == 0 else G6)
        if i < 4: arrow(sl, x + 2.0, 2.6, x + 2.45, 2.6)
    for i, (b, t) in enumerate([("2,980", "shards, verified in Hugging Face"), ("596", "shards per model (exact counts checked)"), ("~9 h", "GPU time (T4) on Modal"), ("5 min", "interval of volume commits and uploads")]):
        stat(sl, MX + i * 3.05, 3.7, b, t, w=2.8)
    bullets(sl, MX, 5.9, CW, 0.9, ["Shard = delta (perturbation), logits, per-step trace, heat-maps and their scales; the clean shard also holds the images", "Five models ran in parallel on Modal; an earlier Colab attempt was dropped after the run was interrupted"], size=12.5, after=3)

# ---- results
def res_success(prs, ds, name):
    sl = S(prs, KICK[4], f"{name}: attack success rate by model" if ds == "imagenet" else f"{name}: attacks flip most labels, but the fine-tuned models are brittle")
    d = piv(a, ds, "success_rate"); heat_table(sl, MX, 1.85, 7.6, [l for _, l in ATT], d, fmt="{:.2f}", lo=0, hi=1, dark_low=False, size=12.5, row_h=0.37)
    if ds == "imagenet":
        side_text(sl, ["**Iterative attacks win:** BIM, PGD and AutoAttack flip 99-100% of labels at ε = 8/255; patches 95-100%.", "**Noise is harmless:** 0-11% flips, so the control is clean.", "**FGSM is weaker** (59% on ViT, 96% on VGG); **JSMA** flips 70-90% by changing few values.", "**Explanation-targeted** keeps the label on about 79% of images, by design."])
    else:
        side_text(sl, ["**Same ordering** as ImageNet: BIM, PGD, AutoAttack and patch flip 95-100% for DenseNet, ResNet, ViT and VGG.", "**Fine-tuned models are brittle:** noise alone flips 16-38% of labels on DenseNet, ResNet and VGG, and 86% on EfficientNet.", "**EfficientNet** behaves differently from the others (noise 86%, explanation-targeted 94%): its fine-tune is being checked, so treat that column with care."])
    note(sl, "Success = predicted class differs from the true class. Mean over 100 images. Darker = higher success. " + ("" if ds == "imagenet" else "CIFAR-10 EfficientNet column to be re-checked."))

def res_gradcam(prs, ds, name):
    sl = S(prs, KICK[4], f"{name}: Grad-CAM similarity to the clean heat-map" if ds == "imagenet" else f"{name}: Grad-CAM is almost fully destroyed by iterative attacks")
    d = piv(s, ds, "ssim", method="gradcam", target="orig"); heat_table(sl, MX, 1.85, 7.6, [l for _, l in ATT], d, lo=0, hi=1, size=12.5, row_h=0.37)
    if ds == "imagenet":
        side_text(sl, ["**Noise barely matters:** SSIM 0.93-0.95 on DenseNet, ResNet and EfficientNet; 0.79 on VGG and 0.66 on ViT.", "**BIM, PGD, AutoAttack, latent:** 0.13-0.42; the maps move to other regions.", "**JSMA and patches** flip labels yet keep Grad-CAM at 0.4-0.9 on the CNNs.", "**Explanation-targeted:** 0.09-0.15 with the label usually kept."])
    else:
        side_text(sl, ["**PGD, BIM, AutoAttack:** SSIM 0.04-0.08 for DenseNet, ResNet, VGG; the heat-map is gone.", "**Noise already lowers it:** 0.44-0.85 on DenseNet, ResNet and VGG.", "**ViT** holds a little better (0.16-0.18).", "**EfficientNet** column unreliable (see success rates)."])
    note(sl, "Grad-CAM (last layer), explaining the original class; SSIM against the clean map, mean over 100 images. Darker = more distortion.")

def res_qual(prs):
    sl = S(prs, KICK[4], "Examples: the same image, five conditions, Grad-CAM overlaid")
    pic(sl, FIG / "qual.png", MX, 1.75, w=8.3, h=4.9, align="l")
    side_text(sl, ["**Noise:** heat-map stays on the object.", "**PGD:** the heat moves to background regions; the label flips.", "**Patch:** in these examples the object stays highlighted although the label flips.", "**Explanation-targeted:** the heat is pushed to a corner or empty region."], x=9.4)
    note(sl, "ResNet-50, ImageNet, three of the 100 images. Number = Grad-CAM SSIM to the clean map; \"label flipped\" = top-1 class changed.")

def res_eps(prs):
    sl = S(prs, KICK[4], "Explanations degrade steadily with ε; on CIFAR-10 they are gone even at 1/255")
    pic(sl, FIG / "eps.png", MX, 1.75, w=8.4, h=4.9, align="l")
    side_text(sl, ["**ImageNet:** BIM and PGD cut Grad-CAM SSIM from 0.59 at 1/255 to 0.22 at 16/255; FGSM from 0.73 to 0.54.", "**Success saturates early** (≥ 0.9 by 2/255 for BIM and PGD) while the explanation keeps degrading: damage is not just a side-effect of flipping the label.", "**CIFAR-10:** SSIM is about 0.12 already at 1/255 for BIM and PGD."], x=9.4, size=14)
    note(sl, "Mean over the five models and 100 images. Top: label-flip rate. Bottom: Grad-CAM SSIM to clean.")

def res_expl(prs):
    sl = S(prs, KICK[4], "Explainers react differently: Grad-CAM is most stable to noise but most hurt by strong attacks")
    pic(sl, FIG / "explainers.png", MX, 1.75, w=8.6, h=4.9, align="l")
    side_text(sl, ["**Grad-CAM:** 0.85 under noise, 0.26 under PGD, 0.11 under the explanation-targeted attack (ImageNet).", "**IG, saliency, LRP** drop less in absolute terms (IG 0.60 to 0.46), but they start lower: noise alone already changes them.", "**LRP** is the most noise-stable (0.90) and still falls to 0.49 under PGD.", "**LIME and SHAP** end around 0.28-0.34 under PGD."], x=9.6, size=13.5, after=8)
    note(sl, "Mean over models (LRP: ResNet and VGG only). LIME (fixed) = clean-image superpixels. SSIM to the clean explanation, original class.")

def res_lime(prs):
    sl = S(prs, KICK[4], "LIME and SHAP: use fixed superpixels, and compare against LIME's own re-run floor")
    pic(sl, FIG / "lime.png", MX, 1.75, w=8.6, h=4.5, align="l")
    side_text(sl, ["**LIME is noisy by itself:** two runs on the same clean image agree at only 0.70 (ImageNet) and 0.55 (CIFAR-10).", "**Fixed superpixels** (clean-image segmentation) separate the attack effect: 0.66-0.79 under noise, 0.24-0.31 under PGD.", "**SHAP** behaves the same way (ImageNet PGD: 0.23-0.40).", "Re-segmenting LIME after the attack mixes explanation change with segmentation change."], x=9.6, size=13.5, after=8)
    note(sl, "20 images (ImageNet) and 10 images (CIFAR-10) per model; mean over the five models.")

def res_models(prs):
    sl = S(prs, KICK[4], "ViT and EfficientNet explanations are the most fragile on ImageNet; DenseNet and ResNet the most stable")
    pic(sl, FIG / "permodel.png", MX, 1.9, w=8.4, h=4.6, align="l")
    side_text(sl, ["**ImageNet, strong attacks:** ViT 0.19, EfficientNet 0.20, VGG 0.29, DenseNet 0.32, ResNet 0.39.", "**ViT is fragile even to noise** (0.66 vs 0.93-0.95 for DenseNet, ResNet, EfficientNet).", "**CIFAR-10:** DenseNet and ResNet fall to 0.06; ViT keeps 0.16 and EfficientNet 0.26 (suspect)."], x=9.4, size=14)
    note(sl, "Bars: mean Grad-CAM SSIM over BIM, PGD, AutoAttack and latent PGD at ε = 8/255. Black ticks: random noise at the same ε.")

def res_traces(prs):
    sl = S(prs, KICK[4], "Attack traces: iterative attacks cross the decision boundary at once; the explanation attack stays above it")
    pic(sl, FIG / "traces.png", MX, 1.95, w=8.6, h=4.2, align="l")
    side_text(sl, ["**BIM and PGD** push the true-class margin below zero after one recorded step; **latent PGD** after about two.", "**The explanation-targeted attack** keeps the margin positive (about +2) with a perturbation of similar size (L2 about 7.5 vs 8 for PGD).", "Every per-step loss, margin, p(true), L∞ and L2 is stored for all 270 runs."], x=9.6, size=14)
    note(sl, "ImageNet, mean over models; the x axis is the recorded step index.")

def res_findings(prs):
    sl = S(prs, KICK[4], "What the Phase 1 numbers say")
    items = [("1", "Attacks distort explanations far beyond noise.", "Grad-CAM SSIM: noise 0.85, PGD 0.26, explanation-targeted 0.11 (ImageNet, mean over models)."),
             ("2", "A flipped label does not mean a broken explanation.", "JSMA and patches flip 70-100% of labels but leave Grad-CAM at 0.47-0.69."),
             ("3", "The reverse also happens.", "The explanation-targeted attack keeps the label on about 79% of images (ImageNet) with SSIM 0.11."),
             ("4", "Architectures differ.", "ViT and EfficientNet are the most fragile; ResNet and DenseNet the most stable (ImageNet, strong attacks)."),
             ("5", "Calibration changes the story.", "ViT looks most fragile in raw SSIM but is only 2.2-2.8x noise damage; DenseNet and EfficientNet reach 17-19x under strong attacks."),
             ("6", "LIME needs a floor.", "LIME agrees with its own re-run at only 0.70 / 0.55, so attack effects must be read against that floor.")]
    for i, (n, t, d) in enumerate(items):
        col, row = i % 2, i // 2; x, y = MX + col * 6.1, 1.95 + row * 1.6
        tb(sl, x, y, 0.6, 0.6, n, size=30, color=G5, after=0); tb(sl, x + 0.6, y + 0.02, 5.3, 0.6, t, size=16, bold=True, line=1.0, after=0); tb(sl, x + 0.6, y + 0.62, 5.3, 0.9, d, size=13, color=G2, line=1.05, after=0)

# ---- metrics
def met_why(prs):
    sl = S(prs, KICK[5], "Raw similarity is hard to read: noise moves some explainers more than others")
    if MP:
        rows = [["Explainer (ImageNet)", "SSIM, noise", "SSIM, PGD", "Damage vs noise"]]
        nm = {"gradcam": "Grad-CAM", "gradcam_mid": "Grad-CAM (mid layer)", "ig": "Integrated Gradients", "saliency": "Saliency", "lrp": "LRP"}
        for k, lab in nm.items():
            c = MP["calib"][f"imagenet/{k}"]; rows.append([lab, f"{c['noise']:.2f}", f"{c['raw_pgd']:.2f}", f"{c['pgd_8']:.1f}x"])
        table(sl, MX, 1.95, 7.3, rows, col_w=[3.0, 1.4, 1.4, 1.7], size=13, row_h=0.5, align=["l", "c", "c", "c"], bold_first_col=True)
    bullets(sl, MX, 5.15, 7.3, 1.6, ["Damage vs noise = (1 - SSIM under PGD) / (1 - SSIM under noise)", "IG and saliency are only 1.1-1.4x worse than noise: their maps are noisy by nature. LRP looks fairly stable (0.49) but is 5x worse than noise, like Grad-CAM"], size=13, after=5)
    card(sl, 8.4, 1.95, 4.2, 4.7, fill=G7); tb(sl, 8.65, 2.15, 3.7, 0.4, "Three problems", size=17, bold=True, after=0)
    bullets(sl, 8.65, 2.7, 3.7, 3.9, ["**No common scale.** An SSIM of 0.4 means different things for IG and for Grad-CAM.", "**No noise reference.** Attack effects are mixed with harmless sensitivity.", "**Label and explanation are not separated.** Silent flips and explanation-only attacks look alike in one number."], size=13, after=7)

METRICS = [["Metric", "What it measures", "Tunable parameters", "Data needed"],
           ["Calibrated Explanation Damage (CED)", "Damage relative to what random noise does to the same explainer", "q (noise quantile), s (similarity), rho (region), beta (strength)", "have it"],
           ["Break rate", "Share of images whose damage exceeds the noise 95th percentile", "q", "have it"],
           ["Quadrant Score", "Label flipped x explanation broken: silent flip, explanation-only, both, neither", "q", "have it"],
           ["Displacement", "Shift of the heat-map's centre and peak; Wasserstein distance", "map normalisation", "have it"],
           ["Affected vs non-affected", "Heat mass inside vs outside the perturbed region (patch location known)", "region definition", "have it"],
           ["Fragility curve", "Area under similarity vs ε; damage per unit of L2", "beta, ε grid", "have it (sweeps)"],
           ["Consensus decay", "Drop in agreement between explainers under attack", "explainer set", "have it"],
           ["Deletion / Insertion drop", "Change of faithfulness AUC, clean vs attacked", "steps, baseline", "model re-runs, small cost"],
           ["Recovery Score", "Share of damage a defence undoes, relative to its ceiling", "ceiling, s", "Phase 3"],
           ["Parameter-sensitivity check", "Does the attack / explainer ranking change when parameters change?", "all of the above", "have it"],
           ["Per-attack, per-explainer presets", "Default parameter sets for each attack family and explainer", "presets", "Phase 2"]]
def met_list(prs):
    sl = S(prs, KICK[5], "Candidate metrics: nine ideas plus three additions", size=28)
    table(sl, MX - 0.3, 1.55, CW + 0.6, METRICS, col_w=[2.9, 5.0, 3.1, 1.8], size=11, row_h=0.4, head_h=0.36, bold_first_col=True)
    note(sl, "\"have it\" = computable from the stored Phase 1 shards without new attack runs.", y=6.72)

def met_ced(prs):
    sl = S(prs, KICK[5], "Headline metric: Calibrated Explanation Damage with tunable parameters")
    eq(sl, r"$D_s(a,i)=1-s\,(E(x_i),\,E(x_i^{a}))$", MX, 2.05, size=24)
    eq(sl, r"$R_q=Q_q\,\{D_s(\mathrm{noise},i)\}$", MX, 2.75, size=24)
    eq(sl, r"$\mathrm{CED}_{q,\beta}(a)=\dfrac{\mathrm{mean}_i\,D_s(a,i)}{R_q}\cdot\left(\dfrac{\|\delta_{\mathrm{noise}}\|_2}{\|\delta_a\|_2}\right)^{\beta}$", MX, 3.5, size=24)
    bullets(sl, MX, 4.85, 6.5, 1.9, ["1 = as damaging as typical random noise; above 1 = worse than noise", "Q = quantile over images; break rate = share of images with D above R(0.95)", "E = explainer, s = similarity (SSIM, Spearman or top-rho IoU), delta = perturbation"], size=13, after=6)
    rows = [["Param.", "Controls", "Default"], ["q", "how strict the noise reference is (median / 95th percentile)", "0.5"], ["s", "similarity measure", "SSIM (IoU for sparse maps)"],
            ["rho", "share of the clean heat-map that is scored", "0.2 (Grad-CAM), 0.05 (IG, LRP)"], ["beta", "damage per unit of perturbation (0 = raw, 1 = per L2)", "0; 1 for sweeps"]]
    table(sl, 7.5, 1.95, 5.1, rows, col_w=[0.9, 3.0, 2.2], size=12, row_h=0.62, bold_first_col=True)
    tb(sl, 7.5, 5.25, 5.1, 1.4, "Presets per attack family and explainer (to be tuned in Phase 2 on held-out images): dense L-inf attacks use beta = 1 in sweeps, patches use the region score, coarse maps use rho = 0.2, pixel-level maps rho = 0.05.", size=12.5, color=G2, line=1.08, after=0)

def met_preview(prs):
    sl = S(prs, KICK[5], "Preview on our data: Grad-CAM damage in multiples of noise damage (ImageNet)")
    if not MP: return
    rows_a = [(k, l) for k, l in ATT[1:]]
    d = np.array([[MP["ced"].get(f"imagenet/{m}/{k}", np.nan) for m in M] for k, _ in rows_a])
    heat_table(sl, MX, 1.9, 7.6, [l for _, l in rows_a], d, fmt="{:.1f}x", lo=0, hi=np.nanmax(d), size=12.5, row_h=0.4, dark_low=False)
    br = lambda k: 100 * np.mean([MP["br"][f"imagenet/{m}/{k}"] for m in M])
    side_text(sl, ["**Strongest:** explanation-targeted (up to 23x noise) and BIM, PGD, AutoAttack, latent (11-19x) on DenseNet, ResNet and EfficientNet.", "**Weakest:** JSMA (1.8-4.3x), FGSM (2.3-6.9x) and 5% patches (2.3-7.5x): label flips with less explanation damage.", "**ViT is only 2.2-2.8x for every attack:** its Grad-CAM is already moved by noise, so raw SSIM overstated its fragility.", f"**Break rate:** PGD {br('pgd_8'):.0f}%, patch 5% {br('patch_5'):.0f}%, JSMA {br('jsma'):.0f}%, explanation-targeted {br('expl_8'):.0f}%."], size=13)
    note(sl, "Preliminary: default parameters (q = 0.5, s = SSIM), noise reference = random noise at 8/255, 100 images per model. Darker = more damage.")

def met_quad(prs):
    sl = S(prs, KICK[5], "Quadrant Score: attacks fall into four different behaviours")
    if not MP: return
    pic(sl, FIG / "quad.png", MX, 1.8, w=8.4, h=4.7, align="l")
    side_text(sl, ["**Silent flip** (label flipped, explanation within noise level): JSMA 42%, patch 5% 18%. An explanation-based detector would miss these.", "**Both:** PGD 95%, BIM 94%, AutoAttack 96%.", "**Explanation-only** (label kept, explanation broken): explanation-targeted 78% of images: the model looks unchanged, its reasoning is not.", "Broken = damage above the noise 95th percentile (q = 0.95)."], x=9.4, size=13.5)
    note(sl, "ImageNet, mean over the five models, Grad-CAM, 100 images each.")

def met_sens(prs):
    sl = S(prs, KICK[5], "Parameter sensitivity: how much do the parameters steer the attack ranking?")
    if not MP: return
    sn = MP["sens"]["imagenet"]; sc = MP["sens"]["cifar10"]
    rows = [["Similarity s", "ImageNet q=0.5", "ImageNet q=0.95", "CIFAR-10 q=0.5", "CIFAR-10 q=0.95"]]
    names = {"ssim": "SSIM (default)", "iou10": "top-10% IoU", "iou20": "top-20% IoU", "iou40": "top-40% IoU"}
    for c, lab in names.items(): rows.append([lab] + [f"{(sn if d == 'i' else sc)['cfg'][f'{c}|{q}']['tau']:.2f}" for d, q in (("i", 0.5), ("i", 0.95), ("c", 0.5), ("c", 0.95))])
    table(sl, MX, 1.95, 7.2, rows, col_w=[2.2, 1.3, 1.3, 1.3, 1.3], size=13, row_h=0.55, head_h=0.7, align=["l", "c", "c", "c", "c"], bold_first_col=True)
    tb(sl, MX, 5.0, 7.2, 0.8, "Kendall tau between the ranking of the 10 attacks under each setting and the default (q = 0.5, SSIM); 1 = identical ranking", size=12, italic=True, color=G3, after=0)
    side_text(sl, ["**q does not reorder attacks;** it only rescales the scale of CED.", f"**The similarity measure does:** ImageNet tau 0.73-0.82 for IoU variants; CIFAR-10 only 0.20-0.47.", f"**Raw SSIM vs CED:** tau {sn['tau_raw_vs_ced']:.2f} (ImageNet) and {sc['tau_raw_vs_ced']:.2f} (CIFAR-10).", "**Use:** report the metric with its parameters and this table, so no ranking is an artefact of a setting."], x=8.3, size=13.5)
    note(sl, "Wickstrom et al. (2024) show metric hyper-parameters can steer rankings; this check makes that visible for our metric.")

def met_recovery(prs):
    sl = S(prs, KICK[5], "Recovery Score (Phase 3): how much of the damage does a defence undo, up to what it can possibly do?")
    eq(sl, r"$\mathrm{Rec}(d)=\dfrac{S(E_{d},E_0)-S(E_{a},E_0)}{S(E_{d}^{\mathrm{clean}},E_0)-S(E_{a},E_0)}$", MX, 2.0, size=26)
    bullets(sl, MX, 3.5, 6.4, 3.0, ["E0: clean explanation; Ea: attacked; Ed: after the defence on the attacked image", "Ceiling: the defence applied to the clean image, because a defence itself changes the explanation", "Clip to [0, 1]; report a joint version with label recovery (label recovery x explanation recovery)", "Reuses CED: damage and recovery use the same calibration"], size=13.5, after=7)
    card(sl, 7.5, 1.95, 5.1, 4.65, fill=G7); tb(sl, 7.75, 2.15, 4.6, 0.4, "Phase 3 plan", size=17, bold=True, after=0)
    bullets(sl, 7.75, 2.7, 4.6, 3.8, ["Input-side defences: JPEG, blur, denoising, randomised resize", "Explanation-side: smoothing and aggregation", "Same 100 images, same attacks; clean-image cost reported", "Per model, explainer and attack"], size=13.5, after=7)

# ---- novelty / roadmap
def novelty(prs):
    sl = S(prs, KICK[6], "What will be new: a calibrated, parameterised way to measure explanation damage and recovery, on an open benchmark")
    items = [("Benchmark breadth", "11 attack families and settings, 5 architectures including ViT, 8 explanation variants on identical images; rarely combined in one study."),
             ("Calibrated metric (CED)", "Damage in multiples of noise damage, with explicit parameters (q, s, rho, beta) and presets per attack and explainer."),
             ("Quadrant Score", "Separates silent flips, explanation-only attacks and combined attacks; shows where explanation-based detection fails."),
             ("Recovery Score with a ceiling", "Measures what a defence restores relative to what it could restore; joins label and explanation recovery."),
             ("Reliability check", "Reports how rankings change with metric parameters, answering known criticism of metric hyper-parameters."),
             ("Open data", "2,980 shards (heat-maps, perturbations, traces) and code released, so others can add metrics without re-running attacks.")]
    for i, (t, d) in enumerate(items):
        col, row = i % 2, i // 2; x, y = MX + col * 6.1, 2.05 + row * 1.55
        card(sl, x, y, 5.85, 1.4, fill=G7); tb(sl, x + 0.2, y + 0.12, 5.5, 0.4, t, size=16, bold=True, after=0); tb(sl, x + 0.2, y + 0.55, 5.5, 0.85, d, size=12.5, color=G2, line=1.05, after=0)
    note(sl, "Novelty is stated against the 288 full texts read; it is not a proof that no related work exists. Displacement and deletion/insertion are used as standard baselines, not claimed as new.")

def roadmap(prs):
    sl = S(prs, KICK[6], "Next steps")
    rows = [["Step", "Content", "Status"], ["Provenance export", "Per-model manifests, CIFAR-10 image list and fine-tuned models copied to Hugging Face", "needs one redeploy"],
            ["CIFAR-10 EfficientNet", "Check its fine-tune accuracy; re-run that model if weak", "after export"], ["Phase 2: metrics", "CED, Quadrant Score, displacement, affected vs non-affected, Deletion/Insertion, fragility curves; tune presets", "next"],
            ["Larger sample", "More images (up to the 776 common-correct) if budget allows", "decision needed"], ["Phase 3: defences", "Input-side and explanation-side defences; Recovery Score", "planned"],
            ["Paper", "Figures, tables, metric definition, release of data and code", "planned"]]
    table(sl, MX, 1.95, CW, rows, col_w=[2.4, 7.4, 2.2], size=13.5, row_h=0.56, bold_first_col=True)
    tb(sl, MX, 6.15, CW, 0.6, "Budget: about 9 GPU-hours used on Modal (estimated $8 to $10 of the $15 credit; the Modal dashboard is the authoritative figure).", size=13, color=G2, after=0)

def sources(prs):
    sl = S(prs, KICK[6], "Key sources", size=28)
    refs = ["Ghorbani, Abid, Zou. Interpretation of neural networks is fragile. AAAI 2019 (arXiv 1710.10547)", "Dombrowski et al. Explanations can be manipulated and geometry is to blame. NeurIPS 2019 (1906.07983)",
            "Heo, Joo, Moon. Fooling neural network interpretations via adversarial model manipulation. NeurIPS 2019 (1902.02041)", "Viering et al. How to manipulate CNNs to make them lie: the GradCAM case. BMVC-W 2019 (1907.10901)",
            "Subramanya, Pillai, Pirsiavash. Fooling network interpretation in image classification. ICCV 2019 (1812.02843)", "Ehsani Oskouie et al. Interpretation of neural networks is susceptible to universal adversarial perturbations. ICASSP 2023 (2212.03095)",
            "Vitrack Tamam et al. Foiling explanations in deep neural networks. TMLR 2023 (2211.14860)", "Brown et al. Making corgis important for honeycomb classification (2110.07120)",
            "Wang et al. Smoothed geometry for robust attribution. NeurIPS 2020 (2006.06643)", "Rieger, Hansen. Aggregating explanation methods for stable and robust explainability (1903.00519)",
            "Lim et al. Building reliable explanations of unreliable neural networks. CVPR 2021 (2103.14332)", "Joo et al. Towards more robust interpretation via local gradient alignment. AAAI 2023 (2211.15900)", "Fel et al. Don't lie to me! Verified perturbation analysis. CVPR 2023 (2202.07728)",
            "Anani et al. Pixel-level certified explanations via randomized smoothing. ICML 2025 (2506.15499)", "Chalasani et al. Concise explanations using adversarial training. ICML 2020 (1810.06583)",
            "Nur et al. Impact of adversarial attacks on deep learning model explainability (2412.11119)", "Subramaniakuppusamy et al. Feature attribution stability suite. CVPR-W 2026 (2604.02532)",
            "Nourelahi et al. How explainable are adversarially-robust CNNs? (2205.13042)", "Gevaert et al. Evaluating feature attribution methods in the image domain. Mach. Learn. 2024 (2202.12270)",
            "Huang et al. SAFARI. ICCV 2023 (2208.09418)", "Mikriukov et al. Unveiling the anatomy of adversarial attacks (2403.16782)", "Hedstrom et al. Quantus (2202.06861); Agarwal et al. OpenXAI (2206.11104)",
            "Croce, Hein. Reliable evaluation of adversarial robustness with an ensemble of attacks (AutoAttack), ICML 2020 (2003.01690)", "Brown et al. Adversarial patch (1712.09665); Adebayo et al. Sanity checks for saliency maps (1810.03292)", "Baniecki, Biecek. Adversarial attacks and defenses in explainable AI: a survey (2306.06123)"]
    tb(sl, MX, 1.75, 5.9, 5.1, refs[:12], size=10.5, color=G1, line=1.05, after=5); tb(sl, 7.0, 1.75, 5.6, 5.1, refs[12:], size=10.5, color=G1, line=1.05, after=5)

def build():
    prs = new_deck()
    title(prs); agenda(prs); project(prs); scope(prs)
    lit_method(prs); lit_usage(prs)
    lit_table(prs, "Attacks on explanations: one new attack, mostly on ResNet or VGG", LIT_ATT, "Source: literature/papers.csv (hand-annotated rows). Images = sample size stated in the paper.")
    lit_table(prs, "Defences: regularisation, smoothing, aggregation and certification dominate", LIT_DEF, "Input-side defences followed by a recovery measurement are rare (Heat and Blur is a partial exception).")
    lit_table(prs, "Evaluation studies and toolkits: closest to ours, but narrow in attacks", LIT_EVAL, "Quantus: its robustness metrics assume the prediction does not change. OpenXAI covers tabular data only.")
    lit_gap(prs)
    setup(prs); attacks_slide(prs); explainers_slide(prs); pipeline(prs)
    res_success(prs, "imagenet", "ImageNet"); res_success(prs, "cifar10", "CIFAR-10")
    res_gradcam(prs, "imagenet", "ImageNet"); res_gradcam(prs, "cifar10", "CIFAR-10")
    res_qual(prs); res_eps(prs); res_expl(prs); res_lime(prs); res_models(prs); res_traces(prs); res_findings(prs)
    met_why(prs); met_list(prs); met_ced(prs); met_preview(prs); met_quad(prs); met_sens(prs); met_recovery(prs)
    novelty(prs); roadmap(prs); sources(prs)
    from .phase1_script import SCRIPT
    for sl, (ttl, txt, key) in zip(prs.slides, SCRIPT):
        sl.notes_slide.notes_text_frame.text = txt + (f"\n\nKey numbers: {key}" if key else "")
    prs.save(OUT); print("saved", OUT, len(prs.slides), "slides")

if __name__ == "__main__":
    build()
