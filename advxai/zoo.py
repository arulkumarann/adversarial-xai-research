"""Model zoo for phase 1: one uniform wrapper around several torchvision classifiers.

Every model takes images in [0, 1] (shape B,3,224,224); the ImageNet mean/std normalisation
is part of the model, so attack budgets (e.g. 8/255) are in pixel space for every architecture.

What a wrapper offers
    model(x)                       logits
    model.gradcam_targets          {"last": module, "mid": module}  - layers used for Grad-CAM
    model.feature_map(x)           (B,K,h,w) map used by CAM, or None when CAM is not defined (VGG, ViT)
    model.cam_weight               (C,K) linear head weight used by CAM, or None
    model.latent_targets           list of modules whose outputs the latent-feature attack disturbs
    model.to_map(t)                turn a hooked output (CNN map or ViT tokens) into (B,K,h,w)

CAM needs  global-average-pool -> linear  at the end of the network (DenseNet, ResNet, EfficientNet).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

MODEL_NAMES = ("densenet121", "resnet50", "efficientnet_b0", "vit_b_16", "vgg16")


class Wrapped(nn.Module):
    def __init__(self, name: str, net: nn.Module, num_classes: int):
        super().__init__()
        self.name, self.net, self.num_classes = name, net, num_classes
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.is_vit = False
        self.cam_weight = None
        self.gradcam_targets: dict[str, nn.Module] = {}
        self.latent_targets: list[nn.Module] = []
        self._feature_fn = None

    def normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, x):
        return self.net(self.normalize(x))

    # ---- CAM -----------------------------------------------------------
    def feature_map(self, x):
        return None if self._feature_fn is None else self._feature_fn(self.normalize(x))

    # ---- hooked output -> (B,K,h,w) -------------------------------------
    def to_map(self, t: torch.Tensor) -> torch.Tensor:
        if self.is_vit:  # tokens (B,1+N,D): drop CLS, reshape to the patch grid
            b, n, d = t.shape
            s = int(round((n - 1) ** 0.5))
            return t[:, 1:, :].reshape(b, s, s, d).permute(0, 3, 1, 2)
        return t


def _freeze(m: nn.Module) -> nn.Module:
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def build(name: str, num_classes: int = 1000, weights: str | None = "imagenet") -> Wrapped:
    """Build a wrapped model. weights='imagenet' loads torchvision ImageNet weights; None = random init
    (used for tests and when a checkpoint is loaded afterwards)."""
    use = weights == "imagenet"
    if name == "densenet121":
        net = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if use else None)
        if num_classes != 1000:
            net.classifier = nn.Linear(1024, num_classes)
        m = Wrapped(name, net, num_classes)
        m.gradcam_targets = {"last": net.features.denseblock4, "mid": net.features.denseblock3}
        m._feature_fn = lambda h: F.relu(net.features(h))
        m.cam_weight = net.classifier.weight
        m.latent_targets = [net.features.denseblock2, net.features.denseblock3, net.features.denseblock4, net.features.norm5]
    elif name == "resnet50":
        net = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1 if use else None)
        if num_classes != 1000:
            net.fc = nn.Linear(2048, num_classes)
        m = Wrapped(name, net, num_classes)
        body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        m.gradcam_targets = {"last": net.layer4, "mid": net.layer3}
        m._feature_fn = lambda h: body(h)
        m.cam_weight = net.fc.weight
        m.latent_targets = [net.layer1, net.layer2, net.layer3, net.layer4]
    elif name == "efficientnet_b0":
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if use else None)
        if num_classes != 1000:
            net.classifier[1] = nn.Linear(1280, num_classes)
        m = Wrapped(name, net, num_classes)
        m.gradcam_targets = {"last": net.features[8], "mid": net.features[6]}
        m._feature_fn = lambda h: net.features(h)
        m.cam_weight = net.classifier[1].weight
        m.latent_targets = [net.features[2], net.features[4], net.features[6], net.features[8]]
    elif name == "vgg16":
        net = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1 if use else None)
        if num_classes != 1000:
            net.classifier[6] = nn.Linear(4096, num_classes)
        m = Wrapped(name, net, num_classes)
        m.gradcam_targets = {"last": net.features[29], "mid": net.features[22]}  # last / previous conv ReLU (14x14 / 28x28)
        m.latent_targets = [net.features[4], net.features[9], net.features[16], net.features[23], net.features[30]]
    elif name == "vit_b_16":
        net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if use else None)
        if num_classes != 1000:
            net.heads.head = nn.Linear(768, num_classes)
        m = Wrapped(name, net, num_classes)
        m.is_vit = True
        layers = net.encoder.layers
        m.gradcam_targets = {"last": layers[-1].ln_1, "mid": layers[7].ln_1}
        m.latent_targets = [layers[2], layers[5], layers[8], layers[11]]
    else:
        raise ValueError(name)
    return m


def load(name: str, num_classes: int = 1000, checkpoint: str | None = None, device=DEVICE) -> Wrapped:
    """ImageNet model (num_classes=1000, torchvision weights) or a fine-tuned checkpoint (e.g. CIFAR-10)."""
    if checkpoint is None:
        if num_classes != 1000:
            raise ValueError("a checkpoint is required when num_classes != 1000")
        m = build(name, 1000, weights="imagenet")
    else:
        m = build(name, num_classes, weights=None)  # right structure; weights come from the checkpoint
        m.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return _freeze(m).to(device)


def build_pretrained_then_replace_head(name: str, num_classes: int) -> Wrapped:
    """ImageNet-pretrained backbone with a new randomly initialised classification head (for CIFAR-10 fine-tuning)."""
    m = build(name, 1000, weights="imagenet")
    net = m.net
    if name == "densenet121":
        net.classifier = nn.Linear(1024, num_classes)
        m.cam_weight = net.classifier.weight
    elif name == "resnet50":
        net.fc = nn.Linear(2048, num_classes)
        m.cam_weight = net.fc.weight
    elif name == "efficientnet_b0":
        net.classifier[1] = nn.Linear(1280, num_classes)
        m.cam_weight = net.classifier[1].weight
    elif name == "vgg16":
        net.classifier[6] = nn.Linear(4096, num_classes)
    elif name == "vit_b_16":
        net.heads.head = nn.Linear(768, num_classes)
    m.num_classes = num_classes
    return m


@torch.no_grad()
def predict(model: Wrapped, x: torch.Tensor):
    probs = F.softmax(model(x.to(next(model.parameters()).device)), 1)
    conf, pred = probs.max(1)
    return pred.cpu(), conf.cpu()
