"""
train_twobranch.py  --  Primary model: two-branch CNN trained from scratch (own design).

Idea: herbs are recognised from two cues at different scales.
  * TEXTURE branch: the centre 128x128 crop of the 224x224 input at full resolution
    (leaf edges, veins, needle/feather structure).
  * GLOBAL branch:  the whole 224x224 input downsampled to 64x64
    (overall bundle/plant shape, stems, colour layout).
Each branch = stack of [Conv3x3 -> BatchNorm -> ReLU -> MaxPool2] blocks + global average pooling.
The two feature vectors are concatenated (fused), then Dropout -> Linear -> 5 class scores.

  texture: 3x128x128 -> 32x64x64 -> 64x32x32 -> 128x16x16 -> 128x8x8 -> GAP -> 128
  global : 3x64x64   -> 32x32x32 -> 64x16x16 -> 128x8x8             -> GAP -> 128
  fused  : 256 -> Dropout(0.3) -> Linear(256, 5)

Training: AdamW (lr 1e-3, weight decay 1e-4), cosine decay, batch 32, class-weighted
cross-entropy, same augmentation as ResNet-18, early stopping on validation macro-F1.

Usage (from the Project folder):
    python scripts/train_twobranch.py                     # full model
    python scripts/train_twobranch.py --branch texture    # ablation: texture branch only
    python scripts/train_twobranch.py --branch global     # ablation: global branch only
    python scripts/train_twobranch.py --summary           # only print layer shapes + parameter count
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import herbs_common as hc


def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


def branch(channels):
    chans = (3,) + tuple(channels)
    return nn.Sequential(*[conv_block(a, b) for a, b in zip(chans[:-1], chans[1:])])


class TwoBranchCNN(nn.Module):
    def __init__(self, n_classes=5, tex_channels=(32, 64, 128, 128), glob_channels=(32, 64, 128),
                 crop=128, low=64, dropout=0.3, use=("texture", "global")):
        super().__init__()
        self.crop, self.low, self.use = crop, low, tuple(use)
        self.texture = branch(tex_channels) if "texture" in self.use else None
        self.globl = branch(glob_channels) if "global" in self.use else None
        fused = (tex_channels[-1] if self.texture else 0) + (glob_channels[-1] if self.globl else 0)
        self.fused_dim = fused
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fused, n_classes))

    def branch_inputs(self, x):
        h, w = x.shape[-2:]
        t, l = (h - self.crop) // 2, (w - self.crop) // 2
        x_tex = x[..., t:t + self.crop, l:l + self.crop]                       # full-resolution centre
        x_glob = F.interpolate(x, size=(self.low, self.low), mode="bilinear",
                               align_corners=False, antialias=True)          # whole image, small
        return x_tex, x_glob

    def forward(self, x):
        x_tex, x_glob = self.branch_inputs(x)
        feats = []
        if self.texture is not None:
            feats.append(self.texture(x_tex).mean(dim=(2, 3)))                # global average pool
        if self.globl is not None:
            feats.append(self.globl(x_glob).mean(dim=(2, 3)))
        return self.head(torch.cat(feats, dim=1))


def summary(model):
    """Layer-by-layer output shapes and parameter counts (for the report's architecture figure)."""
    rows = []
    x = torch.zeros(1, 3, hc.CROP, hc.CROP)
    x_tex, x_glob = model.branch_inputs(x)
    rows.append(("input", list(x.shape[1:]), 0))
    for name, br, inp in [("texture", model.texture, x_tex), ("global", model.globl, x_glob)]:
        if br is None:
            continue
        rows.append((f"{name} input", list(inp.shape[1:]), 0))
        h = inp
        for i, blk in enumerate(br):
            h = blk(h)
            rows.append((f"{name} block {i + 1} (conv3x3-BN-ReLU-pool)", list(h.shape[1:]),
                         sum(p.numel() for p in blk.parameters())))
        rows.append((f"{name} global avg pool", [h.shape[1]], 0))
    rows.append(("concatenate (fused)", [model.fused_dim], 0))
    rows.append(("dropout + linear", [model.head[1].out_features], sum(p.numel() for p in model.head.parameters())))
    total = hc.count_params(model)
    lines = [f"{'layer':<44}{'output shape':<18}{'params':>10}"]
    lines += [f"{n:<44}{'x'.join(map(str, s)):<18}{p:>10,}" for n, s, p in rows]
    lines.append(f"{'TOTAL':<44}{'':<18}{total:>10,}")
    return "\n".join(lines), [{"layer": n, "shape": s, "params": p} for n, s, p in rows], total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", choices=["both", "texture", "global"], default="both")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--aug", choices=["standard", "strong"], default="standard",
                    help="strong = random zoom crops, hue/saturation/greyscale, blur (against source shortcuts)")
    ap.add_argument("--summary", action="store_true", help="print the architecture and exit")
    ap.add_argument("--data", default=str(hc.DATA))
    args = ap.parse_args()

    hc.set_seed()
    use = ("texture", "global") if args.branch == "both" else (args.branch,)
    model = TwoBranchCNN(dropout=args.dropout, use=use)
    text, rows, total = summary(model)
    print(text)
    if args.summary:
        return

    device = hc.device_auto()
    print(f"\nDevice: {device}   threads: {torch.get_num_threads()}")
    loaders = hc.make_loaders(args.batch, args.data, aug=args.aug)
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=hc.class_weights(loaders["train"].dataset.labels).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    history, best = [], {"f1": -1.0, "epoch": 0, "state": None}
    hc.fit(model, loaders, criterion, opt, args.epochs, device, history, best, "train",
           scheduler=sched, patience=args.patience)

    name = "twobranch" if args.branch == "both" else f"twobranch_{args.branch}_only"
    label = "Two-branch CNN" if args.branch == "both" else f"Single-branch CNN ({args.branch} only)"
    if args.aug == "strong":
        name += "_strongaug"
        label += ", strong augmentation"
    settings = {k: v for k, v in vars(args).items() if k not in ("data", "summary")}
    settings.update(input="224x224x3; texture = centre 128x128 crop, global = whole image resized to 64x64",
                    optimizer="AdamW + cosine decay", loss="class-weighted cross-entropy",
                    device=str(device), seed=hc.SEED)
    (hc.RESULTS / f"{name}_architecture.txt").write_text(text + "\n")
    hc.finish(name, label, model, best, history, loaders, criterion, device, settings,
              extra={"n_params": total, "architecture": rows})


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"Total time {(time.time() - t) / 60:.1f} min")
