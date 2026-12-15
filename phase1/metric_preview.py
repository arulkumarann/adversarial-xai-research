"""Preview of the proposed metric on the Phase 1 data (Grad-CAM, target = original class).  Writes results_run3/metric_preview.json
Damage D = 1 - s(clean map, attacked map), s in {SSIM, top-rho IoU}.  Noise reference R_q = q-quantile of D under the noise_8 control.
CED_q(a) = mean_i D_i(a) / R_q     (1 = as damaging as typical noise)      BR_q(a) = share of images with D_i(a) > R_q  (break rate)
Quadrant: label flipped (yes/no) x explanation broken (D_i > R_0.95)."""
import json, numpy as np, pandas as pd
from scipy.stats import kendalltau
R = "phase1/results_run3/"; p = pd.read_csv(R + "per_image_gradcam.csv"); s = pd.read_csv(R + "explanation_similarity.csv")
MAIN = ["fgsm_8", "bim_8", "pgd_8", "jsma", "latent_8", "aa_8", "aa_4", "patch_5", "patch_10", "expl_8"]
M = ["densenet121", "resnet50", "efficientnet_b0", "vit_b_16", "vgg16"]
for c in ("ssim", "iou10", "iou20", "iou40"): p["D_" + c] = 1 - p[c]
out = {"ced": {}, "br": {}, "quad": {}, "sens": {}}
def ref(g, c, q): return float(np.quantile(g[g.attack == "noise_8"]["D_" + c], q))
for ds in ("imagenet", "cifar10"):
    for m in M:
        g = p[(p.dataset == ds) & (p.model == m)]
        r5, r95 = ref(g, "ssim", .5), ref(g, "ssim", .95)
        for a in MAIN + ["noise_8"]:
            x = g[g.attack == a]
            out["ced"][f"{ds}/{m}/{a}"] = float(x.D_ssim.mean() / max(r5, 1e-6))
            out["br"][f"{ds}/{m}/{a}"] = float((x.D_ssim > r95).mean())
            broken = x.D_ssim > r95; fl = x.flipped == 1
            out["quad"][f"{ds}/{m}/{a}"] = dict(silent_flip=float((fl & ~broken).mean()), both=float((fl & broken).mean()),
                                               expl_only=float((~fl & broken).mean()), neither=float((~fl & ~broken).mean()))
    # sensitivity of the attack ranking (mean over the 5 models) to the parameters (similarity s, noise quantile q)
    def rank_vec(c, q):
        v = []
        for a in MAIN:
            v.append(np.mean([p[(p.dataset == ds) & (p.model == m) & (p.attack == a)]["D_" + c].mean() / max(ref(p[(p.dataset == ds) & (p.model == m)], c, q), 1e-6) for m in M]))
        return np.array(v)
    base = rank_vec("ssim", .5); cfg = {}
    for c in ("ssim", "iou10", "iou20", "iou40"):
        for q in (.5, .75, .95):
            v = rank_vec(c, q); cfg[f"{c}|{q}"] = dict(tau=float(kendalltau(base, v)[0]), ced=v.tolist())
    raw = np.array([np.mean([p[(p.dataset == ds) & (p.model == m) & (p.attack == a)].D_ssim.mean() for m in M]) for a in MAIN])
    out["sens"][ds] = dict(attacks=MAIN, cfg=cfg, tau_raw_vs_ced=float(kendalltau(base, raw)[0]), raw=raw.tolist())
# explainer calibration (mean level, ImageNet): (1 - S_attack) / (1 - S_noise)
cal = {}
for ds in ("imagenet", "cifar10"):
    for m in ("gradcam", "gradcam_mid", "ig", "saliency", "lrp"):
        x = s[(s.dataset == ds) & (s.method == m) & (s.target == "orig")].groupby("attack").ssim.mean()
        cal[f"{ds}/{m}"] = dict(noise=float(x["noise_8"]), **{a: float((1 - x[a]) / (1 - x["noise_8"])) for a in ("pgd_8", "aa_8", "patch_5", "expl_8")}, raw_pgd=float(x["pgd_8"]))
out["calib"] = cal
json.dump(out, open(R + "metric_preview.json", "w"), indent=1); print("ok")
