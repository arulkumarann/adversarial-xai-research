"""Phase 1 explainers, generic over the model zoo (advxai/zoo.py).

All functions take a batch x (B,3,224,224) in [0,1] and a class vector c (B,) and return a float32 numpy
array per image, at the NATIVE resolution of the method (7x7 / 14x14 for CAM-type maps, 224x224 otherwise).
Nothing is upsampled or re-scaled here, so the stored arrays can be re-processed any way later.

    gradcam / gradcam_mid   Grad-CAM at the last / a middle stage (min-max scaled to [0,1] per image)
    cam                     CAM (only DenseNet, ResNet, EfficientNet)
    saliency                |d logit_c / d x|, max over colour channels
    ig                      Integrated Gradients (zero baseline, signed, summed over channels)
    lrp                     LRP (zennit, only ResNet-50 and VGG-16; others are recorded as unsupported)
    lime, shap              model-agnostic (reuse advxai.explain)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

CHEAP = ("gradcam", "gradcam_mid", "cam", "saliency", "ig", "lrp")
EXPENSIVE = ("lime", "shap")
ALL_METHODS = CHEAP + EXPENSIVE


def supported(model, method: str) -> bool:
    if method == "cam":
        return model.cam_weight is not None and model._feature_fn is not None
    if method == "lrp":
        return model.name in ("resnet50", "vgg16")
    return True


def minmax(m: torch.Tensor) -> torch.Tensor:
    """Per-image min-max scaling of (B,h,w) maps to [0,1]."""
    flat = m.flatten(1)
    lo, hi = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
    return ((flat - lo) / (hi - lo).clamp_min(1e-12)).view_as(m)


def gradcam_batch(model, x, c, which: str = "last", differentiable: bool = False):
    """Grad-CAM for class c. Returns (raw cam (B,h,w) NOT scaled, logits (B,C)).
    differentiable=True keeps the graph (double backprop) so an attack can optimise through the map."""
    store = {}
    hook = model.gradcam_targets[which].register_forward_hook(lambda m, i, o: store.__setitem__("o", o))
    try:
        xin = x if (differentiable and x.requires_grad) else x.detach().requires_grad_(True)
        logits = model(xin)
        A = store["o"]
        score = logits.gather(1, c.view(-1, 1)).sum()
        (g,) = torch.autograd.grad(score, A, create_graph=differentiable, retain_graph=differentiable)
    finally:
        hook.remove()
    Am, gm = model.to_map(A), model.to_map(g)
    alpha = gm.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((alpha * Am).sum(1))
    return (cam if differentiable else cam.detach()), (logits if differentiable else logits.detach())


@torch.no_grad()
def cam_batch(model, x, c):
    Fm = model.feature_map(x)  # (B,K,h,w)
    w = model.cam_weight[c]  # (B,K)
    return F.relu(torch.einsum("bk,bkhw->bhw", w, Fm))


def saliency_batch(model, x, c):
    xin = x.detach().requires_grad_(True)
    logits = model(xin)
    (g,) = torch.autograd.grad(logits.gather(1, c.view(-1, 1)).sum(), xin)
    return g.abs().amax(1)  # (B,H,W)


def ig_batch(model, x, c, steps: int = 32):
    """Integrated gradients with a zero (black) baseline, midpoint rule. Signed, summed over channels."""
    total = torch.zeros_like(x)
    for k in range(steps):
        xin = ((k + 0.5) / steps * x).detach().requires_grad_(True)
        logits = model(xin)
        (g,) = torch.autograd.grad(logits.gather(1, c.view(-1, 1)).sum(), xin)
        total += g
    return (x * total / steps).sum(1)  # (B,H,W)


def lrp_batch(model, x, c):
    """LRP (epsilon-plus-flat composite) with zennit on the torchvision backbone."""
    from zennit.composites import EpsilonPlusFlat
    from zennit.torchvision import ResNetCanonizer, VGGCanonizer

    canon = ResNetCanonizer() if model.name == "resnet50" else VGGCanonizer()
    comp = EpsilonPlusFlat(canonizers=[canon])
    xin = model.normalize(x).detach().requires_grad_(True)
    out_rel = []
    with comp.context(model.net) as mod:
        out = mod(xin)
        onehot = torch.zeros_like(out)
        onehot[torch.arange(len(c)), c] = out.detach()[torch.arange(len(c)), c]
        (rel,) = torch.autograd.grad(out, xin, grad_outputs=onehot)
    return rel.sum(1)


def explain_cheap(model, x, c, methods=CHEAP) -> dict[str, np.ndarray]:
    """Run the cheap explainers on a batch. Returns {method: (B,h,w) float32}. Unsupported methods are skipped."""
    out: dict[str, np.ndarray] = {}
    for m in methods:
        if not supported(model, m):
            continue
        if m == "gradcam":
            out[m] = minmax(gradcam_batch(model, x, c, "last")[0]).cpu().numpy()
        elif m == "gradcam_mid":
            out[m] = minmax(gradcam_batch(model, x, c, "mid")[0]).cpu().numpy()
        elif m == "cam":
            out[m] = minmax(cam_batch(model, x, c)).cpu().numpy()
        elif m == "saliency":
            out[m] = saliency_batch(model, x, c).detach().cpu().numpy()
        elif m == "ig":
            out[m] = ig_batch(model, x, c).detach().cpu().numpy()
        elif m == "lrp":
            out[m] = lrp_batch(model, x, c).detach().cpu().numpy()
    return out


def explain_expensive(model, x, c, methods=EXPENSIVE, segments=None) -> dict[str, np.ndarray]:
    """LIME / SHAP, one image at a time (library implementations). Returns {method: (B,224,224)}."""
    from . import explain as E

    out = {m: [] for m in methods}
    for i in range(len(x)):
        xi, ci = x[i : i + 1], int(c[i])
        if "lime" in methods:
            out["lime"].append(E.lime_map(model, xi, ci, seed=0, segments=None if segments is None else segments[i]))
        if "shap" in methods:
            out["shap"].append(E.shap_map(model, xi, ci))
    return {m: np.stack(v).astype(np.float32) for m, v in out.items() if v}
