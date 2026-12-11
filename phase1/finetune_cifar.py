"""Fine-tune ImageNet-pretrained models on CIFAR-10 (images upsampled 32 -> 224) so the same pipeline serves both datasets.

    python phase1/finetune_cifar.py --model resnet50 --epochs 2 --train-per-class 2000

Writes checkpoints/<model>_cifar10.pt and checkpoints/<model>_cifar10.json (test accuracy, settings)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from advxai import zoo

LR = {"densenet121": 1e-4, "resnet50": 1e-4, "efficientnet_b0": 2e-4, "vgg16": 3e-5, "vit_b_16": 3e-5}

def up(xb):  # uint8 (B,32,32,3) on device -> float (B,3,224,224) in [0,1]
    x = xb.permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).clamp(0, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=zoo.MODEL_NAMES)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--train-per-class", type=int, default=2000); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="checkpoints"); ap.add_argument("--data", default="data/cifar10")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    tr = torchvision.datasets.CIFAR10(a.data, train=True, download=True); te = torchvision.datasets.CIFAR10(a.data, train=False, download=True)
    t = np.array(tr.targets); idx = np.concatenate([rng.choice(np.where(t == c)[0], a.train_per_class, replace=False) for c in range(10)])
    Xtr = torch.from_numpy(tr.data[idx]).to(zoo.DEVICE); ytr = torch.from_numpy(t[idx]).to(zoo.DEVICE)
    Xte = torch.from_numpy(te.data).to(zoo.DEVICE); yte = torch.tensor(te.targets, device=zoo.DEVICE)
    m = zoo.build_pretrained_then_replace_head(a.model, 10).to(zoo.DEVICE); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=LR[a.model], weight_decay=1e-4)
    steps = a.epochs * (len(idx) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR[a.model], total_steps=steps, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler(enabled=zoo.DEVICE.type == "cuda"); t0 = time.time(); step = 0
    for ep in range(a.epochs):
        perm = torch.randperm(len(idx), device=zoo.DEVICE)
        for i in range(0, len(idx) - a.bs + 1, a.bs):
            b = perm[i:i + a.bs]; x = up(Xtr[b]); flip = torch.rand(len(b), device=zoo.DEVICE) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
            with torch.autocast(zoo.DEVICE.type, dtype=torch.float16, enabled=zoo.DEVICE.type == "cuda"):
                loss = F.cross_entropy(m(x), ytr[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 50 == 0: print(f"{a.model} ep{ep} step {step}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
    m.eval(); correct = 0
    with torch.no_grad():
        for i in range(0, len(Xte), 250):
            with torch.autocast(zoo.DEVICE.type, dtype=torch.float16, enabled=zoo.DEVICE.type == "cuda"):
                correct += (m(up(Xte[i:i + 250])).argmax(1) == yte[i:i + 250]).sum().item()
    acc = correct / len(Xte); Path(a.out).mkdir(exist_ok=True)
    torch.save(m.state_dict(), f"{a.out}/{a.model}_cifar10.pt")
    json.dump(dict(model=a.model, test_accuracy=acc, epochs=a.epochs, train_images=len(idx), lr=LR[a.model], seconds=round(time.time() - t0)), open(f"{a.out}/{a.model}_cifar10.json", "w"), indent=1)
    print(f"{a.model}: CIFAR-10 test accuracy {acc:.4f}")

if __name__ == "__main__":
    main()
