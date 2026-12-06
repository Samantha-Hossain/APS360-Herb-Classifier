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

Multi-crop texture (default, --texture-crops multi): the texture branch no longer assumes a centred
herb. In training it sees ONE random 128x128 crop position per image; at evaluation it sees 5 crops
(centre + 4 corners, covering the whole 224x224 input) and their 128-d features are averaged.
Same weights and parameter count as the centre-crop model.

Protocol (--protocol, see herbs_common.py): "final" (default) trains on Roboflow + new-photo training
splits and selects the epoch on the mean of Roboflow-val and new-source-val macro-F1; "progress" is the
progress-report setup.

Usage (from the Project folder):
    python models/train_twobranch.py                     # final model -> results/twobranch_multicrop_final.*
    python models/train_twobranch.py --seed 1            # another seed -> twobranch_multicrop_final_seed1.*
    python models/train_twobranch.py --aug strong        # tuning variant -> twobranch_strongaug_multicrop_final.*
    python models/train_twobranch.py --epochs 60         # tuning variant -> twobranch_multicrop_final_ep60.*
                                                         #   (every non-default hyperparameter adds a suffix)
    python models/train_twobranch.py --protocol progress --texture-crops centre   # progress-report model -> twobranch.*
    python models/train_twobranch.py --branch texture    # ablation: texture branch only
    python models/train_twobranch.py --branch global     # ablation: global branch only
    python models/train_twobranch.py --summary           # only print layer shapes + parameter count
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
    """texture_crops = "centre": texture branch sees only the centre crop (progress-report model).
    texture_crops = "multi" : training uses ONE random crop position per image (anywhere in the
                              224x224 input); evaluation runs the texture branch on 5 crops (centre +
                              4 corners, together covering the whole input) and AVERAGES the 128-d
                              features. The weights are identical in both modes, so a model trained
                              with "centre" can also be evaluated with "multi" and vice versa."""

    def __init__(self, n_classes=5, tex_channels=(32, 64, 128, 128), glob_channels=(32, 64, 128),
                 crop=128, low=64, dropout=0.3, use=("texture", "global"), texture_crops="centre"):
        super().__init__()
        assert texture_crops in ("centre", "multi")
        self.crop, self.low, self.use, self.texture_crops = crop, low, tuple(use), texture_crops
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

    def texture_views(self, x):
        """Texture-branch crops, shape (B*K, 3, crop, crop), and K (crops per image)."""
        b, _, h, w = x.shape
        c = self.crop
        if self.texture_crops == "centre":
            t, l = (h - c) // 2, (w - c) // 2
            return x[..., t:t + c, l:l + c], 1
        if self.training:   # one random position per image
            ts = torch.randint(0, h - c + 1, (b,)).tolist()
            ls = torch.randint(0, w - c + 1, (b,)).tolist()
            return torch.stack([x[i, :, t:t + c, l:l + c] for i, (t, l) in enumerate(zip(ts, ls))]), 1
        offsets = [((h - c) // 2, (w - c) // 2), (0, 0), (0, w - c), (h - c, 0), (h - c, w - c)]
        crops = torch.stack([x[..., t:t + c, l:l + c] for t, l in offsets], dim=1)   # B x K x 3 x c x c
        return crops.flatten(0, 1), len(offsets)

    def forward(self, x):
        _, x_glob = self.branch_inputs(x)
        feats = []
        if self.texture is not None:
            x_tex, k = self.texture_views(x)
            f = self.texture(x_tex).mean(dim=(2, 3))                          # global average pool
            feats.append(f.view(x.shape[0], k, -1).mean(dim=1))              # average over crops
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
    ap.add_argument("--texture-crops", choices=["multi", "centre"], default="multi",
                    help="multi = random crop position in training, 5 crops averaged at evaluation; "
                         "centre = centre crop only (the progress-report model)")
    ap.add_argument("--seed", type=int, default=hc.SEED)
    ap.add_argument("--protocol", choices=hc.PROTOCOLS, default="final",
                    help="final = multi-source training + selection on Roboflow val and new-source val (adds "
                         "'_final' to the result names); progress = the progress-report setup")
    ap.add_argument("--summary", action="store_true", help="print the architecture and exit")
    ap.add_argument("--data", default=str(hc.DATA))
    args = ap.parse_args()

    hc.set_seed(args.seed)
    use = ("texture", "global") if args.branch == "both" else (args.branch,)
    model = TwoBranchCNN(dropout=args.dropout, use=use, texture_crops=args.texture_crops)
    text, rows, total = summary(model)
    print(text)
    if args.summary:
        return

    device = hc.device_auto()
    print(f"\nDevice: {device}   threads: {torch.get_num_threads()}")
    loaders = hc.make_loaders(args.batch, args.data, aug=args.aug, seed=args.seed, protocol=args.protocol)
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
    if args.texture_crops == "multi" and "texture" in use:   # never overwrites the centre-crop results
        name += "_multicrop"
        label += ", multi-crop texture"
    if args.protocol == "final":
        name += "_final"
        label += ", multi-source"
    # any non-default hyperparameter gets its own result name, so a tuning run never overwrites another run
    short = {"epochs": "ep", "patience": "pat", "batch": "bs", "lr": "lr", "weight_decay": "wd", "dropout": "do"}
    for key, tag in short.items():
        value = getattr(args, key)
        if value != ap.get_default(key):
            name += f"_{tag}{value:g}"
            label += f", {key.replace('_', ' ')} {value:g}"
    if args.seed != hc.SEED:
        name += f"_seed{args.seed}"
        label += f" (seed {args.seed})"
    tex_desc = ("centre 128x128 crop" if args.texture_crops == "centre" else
                "128x128 crops: 1 random position in training, centre + 4 corners averaged at evaluation")
    settings = {k: v for k, v in vars(args).items() if k not in ("data", "summary")}
    settings.update(input=f"224x224x3; texture = {tex_desc}, global = whole image resized to 64x64",
                    optimizer="AdamW + cosine decay", loss="class-weighted cross-entropy",
                    device=str(device))
    hc.RESULTS.mkdir(exist_ok=True)
    (hc.RESULTS / f"{name}_architecture.txt").write_text(text + "\n")
    hc.finish(name, label, model, best, history, loaders, criterion, device, settings,
              extra={"n_params": total, "architecture": rows})


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"Total time {(time.time() - t) / 60:.1f} min")
