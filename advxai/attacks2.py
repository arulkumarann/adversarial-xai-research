"""Phase 1 attacks on batches, generic over the model zoo. Every attack returns (x_adv, trace, extra):

    x_adv   (B,3,H,W) in [0,1]
    trace   (B,T,5) float32 per step: [loss, margin, p_true, linf, l2]   (T=0 columns are zero-filled if not tracked)
    extra   dict of numpy arrays (e.g. the patch mask)

margin = logit(true class) - max logit(other class); an attack succeeds when margin < 0.

    noise        random-sign noise (control, not an attack)
    fgsm         one sign-gradient step
    bim          iterated FGSM, no random start (Kurakin et al.)
    pgd          iterated FGSM with random start (Madry et al.)
    jsma         single-feature saliency attack (L0), one image at a time (reuses advxai.attacks.jsma)
    latent       PGD on the distance between clean and adversarial intermediate features (LAFEAT-inspired)
    autoattack   AutoAttack 'standard' (APGD-CE, APGD-T, FAB-T, Square) through torchattacks
    patch        per-image adversarial patch, fixed area fraction, random location
    expl         explanation-targeted: change the Grad-CAM map while keeping the label (Ghorbani/Dombrowski-style)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import attacks as A0
from . import explain2 as E2

EPS8 = 8 / 255


def _clip01(x):
    return x.clamp(0.0, 1.0)


def margin_of(logits, y):
    true = logits.gather(1, y.view(-1, 1)).squeeze(1)
    other = logits.masked_fill(F.one_hot(y, logits.shape[1]).bool(), -1e9).max(1).values
    return true - other


def _row(model_out, y, x0, xa, loss):
    with torch.no_grad():
        p = F.softmax(model_out, 1).gather(1, y.view(-1, 1)).squeeze(1)
        d = (xa - x0).flatten(1)
        return torch.stack([loss.detach(), margin_of(model_out, y).detach(), p, d.abs().amax(1), d.norm(dim=1)], 1)


def _gen(seed, device):
    return torch.Generator(device="cpu").manual_seed(int(seed))


def noise(model, x, y, eps=EPS8, seed=0, **_):
    g = _gen(seed, x.device)
    sign = (torch.randint(0, 2, x.shape, generator=g) * 2 - 1).float().to(x.device)
    xa = _clip01(x + eps * sign)
    return xa, torch.zeros(len(x), 0, 5), {}


def iterative(model, x, y, eps, alpha, steps, random_start=False, seed=0, **_):
    """FGSM (steps=1, alpha=eps), BIM (random_start=False) and PGD (random_start=True) with a trace."""
    x0 = x.detach()
    xa = x0.clone()
    if random_start:
        g = _gen(seed, x.device)
        xa = _clip01(x0 + ((torch.rand(x0.shape, generator=g) * 2 - 1).to(x0.device) * eps))
    rows = []
    for _ in range(steps):
        xa.requires_grad_(True)
        out = model(xa)
        loss = F.cross_entropy(out, y, reduction="none")
        (grad,) = torch.autograd.grad(loss.sum(), xa)
        rows.append(_row(out, y, x0, xa.detach(), loss))
        xa = xa.detach() + alpha * grad.sign()
        xa = _clip01(torch.min(torch.max(xa, x0 - eps), x0 + eps))
    with torch.no_grad():
        out = model(xa)
        rows.append(_row(out, y, x0, xa, F.cross_entropy(out, y, reduction="none")))
    return xa.detach(), torch.stack(rows, 1).cpu(), {}


def fgsm(model, x, y, eps=EPS8, **kw):
    return iterative(model, x, y, eps, eps, 1, False, **kw)


def bim(model, x, y, eps=EPS8, alpha=2 / 255, steps=10, **kw):
    return iterative(model, x, y, eps, alpha, steps, False, **kw)


def pgd(model, x, y, eps=EPS8, alpha=2 / 255, steps=10, seed=0, **kw):
    return iterative(model, x, y, eps, alpha, steps, True, seed=seed, **kw)


def jsma(model, x, y, gamma=0.02, k=20, theta=1.0, **_):
    outs = [A0.jsma(model, x[i : i + 1], y[i : i + 1], gamma, k, theta) for i in range(len(x))]
    return torch.cat(outs), torch.zeros(len(x), 0, 5), {}


def _latent_feats(model, x):
    store = []
    hooks = [m.register_forward_hook(lambda mod, i, o: store.append(o)) for m in model.latent_targets]
    try:
        model(x)
    finally:
        for h in hooks:
            h.remove()
    return store


def latent(model, x, y, eps=EPS8, alpha=1 / 255, steps=20, seed=0, **_):
    x0 = x.detach()
    with torch.no_grad():
        ref = [f.clone() for f in _latent_feats(model, x0)]
    g = _gen(seed, x.device)
    xa = _clip01(x0 + ((torch.rand(x0.shape, generator=g) * 2 - 1).to(x0.device) * eps))
    rows = []
    for _ in range(steps):
        xa.requires_grad_(True)
        store = []
        hooks = [m.register_forward_hook(lambda mod, i, o: store.append(o)) for m in model.latent_targets]
        try:
            out = model(xa)
        finally:
            for h in hooks:
                h.remove()
        loss = sum(((f - r) ** 2).flatten(1).sum(1) / (r ** 2).flatten(1).sum(1).clamp_min(1e-12) for f, r in zip(store, ref))
        (grad,) = torch.autograd.grad(loss.sum(), xa)
        rows.append(_row(out, y, x0, xa.detach(), loss))
        xa = xa.detach() + alpha * grad.sign()
        xa = _clip01(torch.min(torch.max(xa, x0 - eps), x0 + eps))
    with torch.no_grad():
        out = model(xa)
        rows.append(_row(out, y, x0, xa, torch.zeros(len(x), device=x.device)))
    return xa.detach(), torch.stack(rows, 1).cpu(), {}


def autoattack(model, x, y, eps=EPS8, seed=0, version="standard", **_):
    import torchattacks

    atk = torchattacks.AutoAttack(model, norm="Linf", eps=eps, version=version, n_classes=model.num_classes, seed=seed)
    xa = atk(x.detach(), y)
    return xa.detach(), torch.zeros(len(x), 0, 5), {}


def patch(model, x, y, frac=0.10, steps=100, step=0.05, seed=0, **_):
    """Per-image adversarial patch covering `frac` of the image area at a random location (L0-style budget)."""
    B, _, H, W = x.shape
    s = int(round((frac * H * W) ** 0.5))
    g = _gen(seed, x.device)
    top = torch.randint(0, H - s + 1, (B,), generator=g)
    left = torch.randint(0, W - s + 1, (B,), generator=g)
    mask = torch.zeros(B, 1, H, W, device=x.device)
    for i in range(B):
        mask[i, :, top[i] : top[i] + s, left[i] : left[i] + s] = 1
    P = torch.rand(B, 3, s, s, generator=g).to(x.device)
    x0, rows = x.detach(), []

    def compose(P):
        canvas = torch.zeros_like(x0)
        for i in range(B):
            canvas[i, :, top[i] : top[i] + s, left[i] : left[i] + s] = P[i]
        return x0 * (1 - mask) + canvas * mask

    for _ in range(steps):
        P.requires_grad_(True)
        xa = compose(P)
        out = model(xa)
        loss = F.cross_entropy(out, y, reduction="none")
        (grad,) = torch.autograd.grad(loss.sum(), P)
        rows.append(_row(out, y, x0, xa.detach(), loss))
        P = (P.detach() + step * grad.sign()).clamp(0, 1)
    xa = compose(P).detach()
    with torch.no_grad():
        out = model(xa)
        rows.append(_row(out, y, x0, xa, F.cross_entropy(out, y, reduction="none")))
    return xa, torch.stack(rows, 1).cpu(), {"mask": mask.cpu().numpy().astype(np.uint8), "top": top.numpy(), "left": left.numpy(), "side": np.array(s)}


def expl(model, x, y, **kw):
    """Explanation-targeted attack (see _expl). ViT needs the plain 'math' attention kernel: the fused kernels have no
    second derivative, which Grad-CAM-through-the-attack requires."""
    if getattr(model, "is_vit", False):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            return _expl(model, x, y, **kw)
    return _expl(model, x, y, **kw)


def _expl(model, x, y, eps=EPS8, alpha=1 / 255, steps=20, lam=10.0, seed=0, **_):
    """Explanation-targeted attack: maximise the cosine distance between the Grad-CAM map of x' and of x while a
    hinge penalty keeps the true label (margin >= 1). Needs double backprop through the model."""
    x0 = x.detach()
    with torch.enable_grad():
        M0, _ = E2.gradcam_batch(model, x0, y, "last")
    M0 = M0.flatten(1)
    g = _gen(seed, x.device)
    xa = _clip01(x0 + ((torch.rand(x0.shape, generator=g) * 2 - 1).to(x0.device) * eps))
    rows = []
    for _ in range(steps):
        xa = xa.detach().requires_grad_(True)
        M, out = E2.gradcam_batch(model, xa, y, "last", differentiable=True)
        cos = F.cosine_similarity(M.flatten(1), M0, dim=1, eps=1e-8)
        pen = F.relu(1.0 - margin_of(out, y))
        loss = (1 - cos) - lam * pen
        (grad,) = torch.autograd.grad(loss.sum(), xa)
        rows.append(_row(out, y, x0, xa.detach(), loss))
        xa = xa.detach() + alpha * grad.sign()
        xa = _clip01(torch.min(torch.max(xa, x0 - eps), x0 + eps))
    with torch.no_grad():
        out = model(xa)
        rows.append(_row(out, y, x0, xa, torch.zeros(len(x), device=x.device)))
    return xa.detach(), torch.stack(rows, 1).cpu(), {}


# name -> (function, kwargs). Names are the keys used in the stored shards.
E = 1 / 255
ATTACKS: dict[str, tuple] = {
    "noise_8": (noise, dict(eps=8 * E)),
    "fgsm_8": (fgsm, dict(eps=8 * E)),
    "bim_8": (bim, dict(eps=8 * E, alpha=2 * E, steps=10)),
    "pgd_8": (pgd, dict(eps=8 * E, alpha=2 * E, steps=10)),
    "jsma": (jsma, dict(gamma=0.02, k=20, theta=1.0)),
    "latent_8": (latent, dict(eps=8 * E, alpha=1 * E, steps=20)),
    "aa_8": (autoattack, dict(eps=8 * E)),
    "aa_4": (autoattack, dict(eps=4 * E)),
    "patch_5": (patch, dict(frac=0.05)),
    "patch_10": (patch, dict(frac=0.10)),
    "expl_8": (expl, dict(eps=8 * E, alpha=1 * E, steps=20)),
}
# epsilon sweeps (curves): only the cheap explainers are recorded for these
SWEEP_EPS = (1, 2, 4, 16)
SWEEPS: dict[str, tuple] = {}
for e in SWEEP_EPS:
    SWEEPS[f"fgsm_{e}"] = (fgsm, dict(eps=e * E))
    SWEEPS[f"bim_{e}"] = (bim, dict(eps=e * E, alpha=max(e / 4, 0.25) * E, steps=10))
    SWEEPS[f"pgd_{e}"] = (pgd, dict(eps=e * E, alpha=max(e / 4, 0.25) * E, steps=10))
    SWEEPS[f"latent_{e}"] = (latent, dict(eps=e * E, alpha=max(e / 8, 0.125) * E, steps=20))
ALL_ATTACKS = {**ATTACKS, **SWEEPS}


def run(name: str, model, x, y, seed: int):
    fn, kw = ALL_ATTACKS[name]
    return fn(model, x, y, seed=seed, **kw)
