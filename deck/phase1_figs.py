"""Figures for the Phase 1 deck (greyscale, serif: same look as the earlier deck).  python -m deck.phase1_figs"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn.functional as F

R = Path("phase1/results_run3"); OUT = Path("deck/_fig"); OUT.mkdir(exist_ok=True)
DATA = Path("/home/user/phase1_data_run3/phase1_run3")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4d4d4d", "axes.labelcolor": "#111111",
                     "xtick.color": "#2b2b2b", "ytick.color": "#2b2b2b", "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": .7,
                     "axes.axisbelow": True, "legend.frameon": False})
M = ["densenet121", "resnet50", "efficientnet_b0", "vit_b_16", "vgg16"]
ML = {"densenet121": "DenseNet-121", "resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "vit_b_16": "ViT-B/16", "vgg16": "VGG-16"}
GREY = ["#111111", "#4d4d4d", "#8f8f8f", "#bdbdbd", "#6e6e6e"]
MK = ["o", "s", "^", "D", "v"]; LS = ["-", "--", "-.", ":", (0, (5, 1))]
a = pd.read_csv(R / "attack_summary.csv"); s = pd.read_csv(R / "explanation_similarity.csv"); e = pd.read_csv(R / "expensive_similarity.csv")
DS = {"imagenet": "ImageNet", "cifar10": "CIFAR-10"}

def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 1  epsilon sweeps: success rate and Grad-CAM SSIM (mean over 5 models)
def eps():
    fams = ["fgsm", "bim", "pgd", "latent"]; names = {"fgsm": "FGSM", "bim": "BIM", "pgd": "PGD", "latent": "Latent PGD"}; E = [1, 2, 4, 8, 16]
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 6.4), sharex=True)
    for j, ds in enumerate(DS):
        for i, (tab, col, lab, flt) in enumerate([(a, "success_rate", "Attack success rate", {}), (s, "ssim", "Grad-CAM similarity to clean (SSIM)", {"method": "gradcam", "target": "orig"})]):
            x = tab[tab.dataset == ds]
            for k, f in enumerate(fams):
                for kk, v in flt.items(): x = x[x[kk] == v]
                y = [x[x.attack == f"{f}_{ee}"][col].mean() for ee in E]
                ax[i, j].plot(E, y, color=GREY[k], marker=MK[k], ls=LS[k], lw=2, ms=6, label=names[f])
            ax[i, j].set_ylim(0, 1.05); ax[i, j].set_xscale("log", base=2); ax[i, j].set_xticks(E); ax[i, j].set_xticklabels([f"{v}/255" for v in E])
            if j == 0: ax[i, j].set_ylabel(lab)
            if i == 0: ax[i, j].set_title(DS[ds], fontweight="bold")
    ax[1, 0].set_xlabel("perturbation budget ε"); ax[1, 1].set_xlabel("perturbation budget ε"); ax[0, 0].legend(loc="lower right", ncol=2)
    fig.tight_layout(); save(fig, "eps.png")

# 2  explainer comparison (mean over models, ImageNet and CIFAR-10)
def explainers():
    atk = ["noise_8", "fgsm_8", "pgd_8", "aa_8", "patch_5", "expl_8"]; an = ["Noise", "FGSM", "PGD", "AutoAttack", "Patch 5%", "Expl.-targeted"]
    meths = [("gradcam", s, "Grad-CAM"), ("ig", s, "Integrated Gradients"), ("saliency", s, "Saliency"), ("lrp", s, "LRP"), ("lime_fixed", e, "LIME (fixed)"), ("shap", e, "SHAP")]
    sh = ["", "//", "xx", "..", "\\\\", "++"]; fc = ["#111111", "#4d4d4d", "#8f8f8f", "#bdbdbd", "#6e6e6e", "#e3e3e3"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.6), sharey=True)
    for j, ds in enumerate(DS):
        w = .13
        for k, (m, t, lab) in enumerate(meths):
            y = [t[(t.dataset == ds) & (t.method == m) & (t.attack == at) & (t.target == "orig")].ssim.mean() for at in atk]
            ax[j].bar(np.arange(len(atk)) + (k - 2.5) * w, y, w * .95, color=fc[k], edgecolor="#111111", lw=.6, hatch=sh[k] if k else "", label=lab)
        ax[j].set_xticks(range(len(atk))); ax[j].set_xticklabels(an, rotation=18); ax[j].set_title(DS[ds], fontweight="bold"); ax[j].set_ylim(0, 1)
    ax[0].set_ylabel("similarity to clean explanation (SSIM)"); ax[0].legend(ncol=2, loc="upper right", fontsize=9)
    fig.tight_layout(); save(fig, "explainers.png")

# 3  per-model robustness (mean SSIM over strong attacks)
def permodel():
    strong = ["bim_8", "pgd_8", "aa_8", "latent_8"]; fig, ax = plt.subplots(figsize=(10.5, 4.6)); w = .36
    for j, (ds, fcol) in enumerate([("imagenet", "#4d4d4d"), ("cifar10", "#bdbdbd")]):
        y = [s[(s.dataset == ds) & (s.model == m) & (s.method == "gradcam") & (s.target == "orig") & s.attack.isin(strong)].ssim.mean() for m in M]
        n = [s[(s.dataset == ds) & (s.model == m) & (s.method == "gradcam") & (s.target == "orig") & (s.attack == "noise_8")].ssim.mean() for m in M]
        b = ax.bar(np.arange(5) + (j - .5) * w, y, w * .95, color=fcol, edgecolor="#111111", lw=.6, label=f"{DS[ds]}, strong attacks")
        ax.plot(np.arange(5) + (j - .5) * w, n, ls="none", marker="_", ms=26, mew=2.5, color="#111111", label="random noise (same ε)" if j == 0 else None)
        for xx, v in zip(np.arange(5) + (j - .5) * w, y): ax.text(xx, v + .015, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([ML[m] for m in M]); ax.set_ylim(0, 1); ax.set_ylabel("Grad-CAM SSIM to clean")
    ax.legend(ncol=3, loc="upper center", fontsize=10, bbox_to_anchor=(.5, 1.12)); fig.tight_layout(); save(fig, "permodel.png")

# 4  LIME / SHAP vs the LIME self-similarity floor
def lime():
    atk = ["noise_8", "fgsm_8", "pgd_8", "aa_8", "patch_5", "expl_8"]; an = ["Noise", "FGSM", "PGD", "AutoAttack", "Patch 5%", "Expl.-targeted"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    for j, ds in enumerate(DS):
        w = .27
        for k, (m, lab, c) in enumerate([("lime", "LIME (re-segmented)", "#bdbdbd"), ("lime_fixed", "LIME (fixed superpixels)", "#6e6e6e"), ("shap", "SHAP", "#111111")]):
            y = [e[(e.dataset == ds) & (e.method == m) & (e.attack == at)].ssim.mean() for at in atk]
            ax[j].bar(np.arange(6) + (k - 1) * w, y, w * .95, color=c, edgecolor="#111111", lw=.6, label=lab)
        fl = e[(e.dataset == ds) & (e.attack == "lime_floor")].ssim.mean()
        ax[j].axhline(fl, color="#111111", ls="--", lw=1.5, label=f"LIME vs its own re-run ({fl:.2f})")
        ax[j].set_xticks(range(6)); ax[j].set_xticklabels(an, rotation=18); ax[j].set_title(DS[ds], fontweight="bold"); ax[j].set_ylim(0, 1)
    ax[0].set_ylabel("similarity to clean (SSIM)"); ax[0].legend(fontsize=9, ncol=1, loc="upper right"); fig.tight_layout(); save(fig, "lime.png")

# 5  attack convergence (ImageNet, mean over models): true-class margin per iteration
def traces():
    t = json.load(open(R / "traces_mean.json")); fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for k, (f, lab) in enumerate([("bim_8", "BIM"), ("pgd_8", "PGD"), ("latent_8", "Latent PGD"), ("expl_8", "Expl.-targeted")]):
        arr = np.mean([np.array(t[f"imagenet/{m}/{f}"]) for m in M if f"imagenet/{m}/{f}" in t], axis=0)
        ax[0].plot(range(len(arr)), arr[:, 1], color=GREY[k], marker=MK[k], ls=LS[k], lw=2, ms=5, label=lab)
        ax[1].plot(range(len(arr)), arr[:, 4], color=GREY[k], marker=MK[k], ls=LS[k], lw=2, ms=5, label=lab)
    ax[0].axhline(0, color="#111111", lw=.8); ax[0].set_ylabel("true-class margin (logit)"); ax[1].set_ylabel("perturbation L2 norm")
    for x in ax: x.set_xlabel("recorded attack step"); x.set_xticks(range(0, 21, 5))
    ax[0].legend(fontsize=10); fig.tight_layout(); save(fig, "traces.png")

# 6  qualitative grid: ResNet-50 / ImageNet, clean vs attacked, with Grad-CAM
def qual():
    import sys; sys.path.insert(0, "phase1"); from summarise import unpack
    atk = [("clean", "Clean"), ("noise_8", "Random noise"), ("pgd_8", "PGD"), ("patch_5", "Patch 5%"), ("expl_8", "Expl.-targeted")]
    idx = [1, 4, 6]; d = DATA / "imagenet" / "resnet50" / "cheap" / "0000"; zc = np.load(d / "clean.npz"); lab = json.load(open("phase1/selection_imagenet.json"))["names"]
    fig, ax = plt.subplots(len(idx), len(atk), figsize=(11.5, 2.3 * len(idx) + .5))
    A = unpack(zc, "gradcam", "orig")
    for c, (k, name) in enumerate(atk):
        za = None if k == "clean" else np.load(d / f"{k}.npz"); B = A if za is None else unpack(za, "gradcam", "orig")
        for r, i in enumerate(idx):
            x = zc["x"][i].transpose(1, 2, 0).astype(np.float32) / 255
            if za is not None: x = np.clip(x + za["delta"][i].astype(np.float32).transpose(1, 2, 0), 0, 1)
            ax[r, c].imshow(x); ax[r, c].imshow(B[i], cmap="inferno", alpha=.5, vmin=0, vmax=1); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(name, fontsize=13, fontweight="bold")
            if za is not None:
                ax[r, c].text(4, 218, f"SSIM {float(__import__('skimage.metrics', fromlist=['x']).structural_similarity(A[i], B[i], data_range=1.0)):.2f}" + ("  label flipped" if za["pred"][i] != za["y"][i] else ""),
                              color="white", fontsize=9, bbox=dict(facecolor="black", alpha=.6, pad=1.5, lw=0))
    fig.subplots_adjust(wspace=.03, hspace=.06); save(fig, "qual.png")

def hero():
    import sys; sys.path.insert(0, "phase1"); from summarise import unpack
    d = DATA / "imagenet" / "resnet50" / "cheap" / "0000"; zc, za = np.load(d / "clean.npz"), np.load(d / "pgd_8.npz"); A, B = unpack(zc, "gradcam", "orig"), unpack(za, "gradcam", "orig"); i = 1
    x0 = zc["x"][i].transpose(1, 2, 0).astype(np.float32) / 255; x1 = np.clip(x0 + za["delta"][i].astype(np.float32).transpose(1, 2, 0), 0, 1)
    fig, ax = plt.subplots(2, 2, figsize=(4.05, 4.4), gridspec_kw={"hspace": .12, "wspace": .04})
    for r, (img, h, lab) in enumerate([(x0, A[i], "Clean"), (x1, B[i], "PGD attack")]):
        ax[r, 0].imshow(img); ax[r, 0].set_title(lab, fontsize=13); ax[r, 1].imshow(img); ax[r, 1].imshow(h, cmap="inferno", alpha=.55, vmin=0, vmax=1); ax[r, 1].set_title("Grad-CAM", fontsize=13)
    for q in ax.ravel(): q.axis("off")
    save(fig, "hero.png")

def quad():
    mp = json.load(open(R / "metric_preview.json")); atk = ["noise_8", "fgsm_8", "bim_8", "pgd_8", "jsma", "aa_8", "patch_5", "patch_10", "expl_8"]
    an = ["Noise", "FGSM", "BIM", "PGD", "JSMA", "AutoAtt.", "Patch 5%", "Patch 10%", "Expl.-targ."]
    keys = [("neither", "neither", "#f3f3f3"), ("silent_flip", "silent flip (label flipped, explanation within noise level)", "#bdbdbd"), ("both", "both flipped and broken", "#4d4d4d"), ("expl_only", "explanation-only (label kept, explanation broken)", "#111111")]
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); bottom = np.zeros(len(atk))
    for k, lab, c in keys:
        v = np.array([np.mean([mp["quad"][f"imagenet/{m}/{a_}"][k] for m in M]) for a_ in atk]); ax.bar(range(len(atk)), v, bottom=bottom, color=c, edgecolor="#111111", lw=.6, label=lab); bottom += v
    ax.set_xticks(range(len(atk))); ax.set_xticklabels(an, rotation=20); ax.set_ylabel("share of images"); ax.set_ylim(0, 1); ax.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=2)
    fig.tight_layout(); save(fig, "quad.png")

if __name__ == "__main__":
    import sys
    for f in (eps, explainers, permodel, lime, traces, qual, hero) + ((quad,) if (R / "metric_preview.json").exists() else ()): f(); print(f.__name__)
