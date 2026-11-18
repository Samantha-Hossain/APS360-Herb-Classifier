"""
report_figures.py  --  compact figures for the progress report (written to figures/).
All figures are drawn at the report's text width (5.5 in), so font sizes are true sizes.

  fig_overview.png     input photo -> classifier -> 5 class probabilities (project description)
  fig_models.png       HOG+SVM, ResNet-18 and two-branch CNN with input sizes and feature shapes
  fig_data.png         one cleaned training image per class vs one never-seen (own/web) image per class
  fig_qualitative.png  never-seen images: true label, two-branch CNN prediction, ResNet-18 prediction

Needs results/twobranch.pt and results/resnet18.pt (from the training scripts).
Usage (from the Project folder):  python scripts/report_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent))
import herbs_common as hc
from train_twobranch import TwoBranchCNN

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = hc.PROJECT / "figures"
W = 5.5   # ICLR text width in inches
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
C_IN, C_TEX, C_GLOB, C_FUSE, C_BASE = "#e8eef7", "#d8ecd5", "#fbe5c8", "#ead7ef", "#eeeeee"


def load_models():
    tb = TwoBranchCNN()
    tb.load_state_dict(torch.load(hc.RESULTS / "twobranch.pt", map_location="cpu"))
    rn = resnet18()
    rn.fc = nn.Linear(512, len(hc.CLASSES))
    rn.load_state_dict(torch.load(hc.RESULTS / "resnet18.pt", map_location="cpu"))
    return tb.eval(), rn.eval()


@torch.inference_mode()
def probs(model, ds):
    x = torch.stack([hc.EVAL_TF(im) for im in ds.images])
    return torch.softmax(model(x), 1).numpy()


def img(t, crop=True):
    a = t.permute(1, 2, 0).numpy()
    return a[16:240, 16:240] if crop else a     # centre 224 crop = what the model sees


# ------------------------------------------------------------------ diagram helpers
def box(ax, x, y, w, h, text, color, fs=5.9, bold=False, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=color, ec="#555555", lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, x0, y0, x1, y1, lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#444444", lw=lw, shrinkA=0, shrinkB=0))


def row(ax, y, h, items):
    for i, (x, w, t, c) in enumerate(items):
        box(ax, x, y, w, h, t, c)
        if i:
            arrow(ax, items[i - 1][0] + items[i - 1][1], y + h / 2, x, y + h / 2)


def fig_models():
    fig, ax = plt.subplots(figsize=(W, 3.1))
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 58)
    ax.axis("off")
    h, tf = 6.5, 7
    # ---- (a) HOG + SVM
    y = 47.5
    ax.text(0, y + h + 1.2, "(a) Baseline 1: HOG + linear SVM (no deep learning)", fontsize=tf, fontweight="bold")
    row(ax, y, h, [(0, 16, "Input\n128×128×1", C_IN), (20, 23, "HOG: 9 bins,\n8×8 cells, 2×2 blocks", C_BASE),
                   (47, 13, "Feature\n8,100-d", C_BASE), (64, 15, "Linear SVM\n(balanced)", C_BASE),
                   (83, 13, "5 class\nscores", C_FUSE)])
    # ---- (b) ResNet-18
    y = 33.5
    ax.text(0, y + h + 1.2, "(b) Baseline 2: ResNet-18, ImageNet-pretrained, fine-tuned (11.2M parameters)",
            fontsize=tf, fontweight="bold")
    row(ax, y, h, [(0, 16, "Input\n224×224×3", C_IN), (20, 23, "ResNet-18 backbone\n(ImageNet weights)", C_BASE),
                   (47, 13, "Avg pool\n512-d", C_BASE), (64, 15, "Linear\n512→5", C_BASE),
                   (83, 13, "5 class\nscores", C_FUSE)])
    # ---- (c) two-branch CNN
    ax.text(0, 27.6, "(c) Primary model: two-branch CNN, own design, from scratch (335,941 parameters)",
            fontsize=tf, fontweight="bold")
    hb = 8.5
    yt, yg = 16.0, 3.5
    ym = (yt + yg) / 2 + (hb - h) / 2
    box(ax, 0, ym, 14, h, "Input\n224×224×3", C_IN)
    box(ax, 17, yt, 14, hb, "Centre crop\n128×128×3\n(leaf texture)", C_TEX)
    box(ax, 17, yg, 14, hb, "Whole image\nto 64×64×3\n(bundle shape)", C_GLOB)
    arrow(ax, 14, ym + h / 2, 17, yt + hb / 2)
    arrow(ax, 14, ym + h / 2, 17, yg + hb / 2)
    box(ax, 34, yt, 26, hb, "Texture branch: 4 blocks*\n64²×32 → 32²×64\n→ 16²×128 → 8²×128", C_TEX)
    box(ax, 34, yg, 26, hb, "Global branch: 3 blocks*\n32²×32 → 16²×64\n→ 8²×128", C_GLOB)
    arrow(ax, 31, yt + hb / 2, 34, yt + hb / 2)
    arrow(ax, 31, yg + hb / 2, 34, yg + hb / 2)
    box(ax, 63, yt + 1, 11, h, "Avg pool\n128-d", C_TEX)
    box(ax, 63, yg + 1, 11, h, "Avg pool\n128-d", C_GLOB)
    arrow(ax, 60, yt + hb / 2, 63, yt + hb / 2)
    arrow(ax, 60, yg + hb / 2, 63, yg + hb / 2)
    box(ax, 77, ym, 10, h, "Concat\n256-d", C_FUSE)
    arrow(ax, 74, yt + hb / 2, 77, ym + h * 0.8)
    arrow(ax, 74, yg + hb / 2, 77, ym + h * 0.2)
    box(ax, 89.5, ym - 1, 12.5, h + 2, "Dropout 0.3\nLinear\n256→5", C_FUSE)
    arrow(ax, 87, ym + h / 2, 89.5, ym + h / 2)
    ax.text(34, 0.3, "*block = Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2;  maps shown as H²×channels",
            fontsize=6, style="italic", color="#444444")
    fig.savefig(OUT / "fig_models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_overview(ds_ext, p_tb):
    """One never-seen kitchen photo that the two-branch CNN classifies correctly and confidently."""
    y = np.array(ds_ext.labels)
    pred = p_tb.argmax(1)
    ok = np.flatnonzero(pred == y)
    i = int(ok[np.argmax(p_tb[ok, y[ok]])])
    fig = plt.figure(figsize=(W, 1.45))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.32, 1.25, 0.75, 1.55], wspace=0.0)
    ax = fig.add_subplot(gs[0])
    ax.imshow(img(ds_ext.images[i]))
    ax.set_title("Input: photo, 224×224×3", fontsize=7)
    ax.axis("off")
    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    box(ax, 0.0, 0.2, 1.0, 0.6, "Herb classifier\n(CNN)", C_FUSE, fs=8, bold=True, r=0.08)
    for k, (x0, x1) in ((1, (0.1, 0.9)), (3, (0.05, 0.35))):
        a = fig.add_subplot(gs[k])
        a.axis("off")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        arrow(a, x0, 0.5, x1, 0.5, lw=1.3)
    ax = fig.add_subplot(gs[4])
    pr = p_tb[i]
    colors = ["#4c8c4a" if k == pr.argmax() else "#b9c9b8" for k in range(len(hc.CLASSES))]
    ax.barh(range(len(hc.CLASSES))[::-1], pr, color=colors)
    ax.set_yticks(range(len(hc.CLASSES))[::-1], hc.NAMES, fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.tick_params(labelsize=6.5)
    ax.set_title(f"Output: probability per class", fontsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return hc.NAMES[y[i]], float(pr.max())


def fig_data(ds_train, ds_ext):
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(2, 5, figsize=(W, 2.35))
    for k in range(len(hc.CLASSES)):
        for r, ds in enumerate((ds_train, ds_ext)):
            idx = np.flatnonzero(np.array(ds.labels) == k)
            ax = axes[r, k]
            ax.axis("off")
            if len(idx):
                ax.imshow(img(ds.images[int(rng.choice(idx))], crop=False))
            if r == 0:
                ax.set_title(hc.NAMES[k], fontsize=7.5)
    axes[0, 0].text(-0.08, 0.5, "Roboflow\n(train)", transform=axes[0, 0].transAxes, ha="right", va="center",
                    fontsize=7)
    axes[1, 0].text(-0.08, 0.5, "Own / web\n(never seen)", transform=axes[1, 0].transAxes, ha="right", va="center",
                    fontsize=7)
    plt.subplots_adjust(wspace=0.04, hspace=0.06)
    fig.savefig(OUT / "fig_data.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def fig_qualitative(ds_ext, p_tb, p_rn):
    y = np.array(ds_ext.labels)
    tb, rn = p_tb.argmax(1), p_rn.argmax(1)
    rng = np.random.default_rng(3)
    groups = [np.flatnonzero((tb != y) & (rn == y)), np.flatnonzero((tb == y) & (rn == y)),
              np.flatnonzero((tb != y) & (rn != y))]
    pick = []
    for g, n in zip(groups, [2, 1, 1]):
        g = list(rng.permutation(g))
        g.sort(key=lambda i: [y[j] for j in pick].count(y[i]))   # prefer classes not shown yet
        pick += g[:n]
    fig, axes = plt.subplots(1, len(pick), figsize=(W, 1.95))
    for ax, i in zip(np.atleast_1d(axes), pick):
        ax.imshow(img(ds_ext.images[i]))
        ax.axis("off")
        mark = lambda p: "✓" if p == y[i] else "✗"
        ax.set_title(f"True: {hc.NAMES[y[i]]}\nTwo-branch: {hc.NAMES[tb[i]]} {mark(tb[i])}\n"
                     f"ResNet-18: {hc.NAMES[rn[i]]} {mark(rn[i])}", fontsize=6.2, linespacing=1.25)
    plt.subplots_adjust(wspace=0.05)
    fig.savefig(OUT / "fig_qualitative.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    return {"twobranch_wrong_resnet_right": int(len(groups[0])), "both_right": int(len(groups[1])),
            "both_wrong": int(len(groups[2])), "twobranch_right_resnet_wrong": int(((tb == y) & (rn != y)).sum())}


def fig_curves():
    """Two-branch CNN learning curves (loss and macro-F1), report size."""
    import json
    r = json.loads((hc.RESULTS / "twobranch.json").read_text())
    hist, best = r["history"], r["best_epoch"]
    ep = [x["epoch"] for x in hist]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75))
    for ax, key, lab in [(axes[0], "loss", "Loss (weighted CE)"), (axes[1], "f1", "Macro-F1")]:
        ax.plot(ep, [x[f"train_{key}"] for x in hist], "-", lw=1.1, label="train (augmented)")
        ax.plot(ep, [x[f"val_{key}"] for x in hist], "-", lw=1.1, label="validation")
        ax.axvline(best, color="gray", ls="--", lw=0.8, label=f"selected epoch ({best})")
        ax.set_xlabel("Epoch", fontsize=7)
        ax.set_ylabel(lab, fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].legend(fontsize=6, loc="lower right")
    plt.tight_layout(w_pad=2)
    fig.savefig(OUT / "fig_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    fig_models()
    fig_curves()
    tb, rn = load_models()
    ds_train = hc.HerbImages("train")
    ds_ext = hc.HerbImages(["own_dev", "web_dev"])
    p_tb_ext = probs(tb, ds_ext)
    print("overview example:", fig_overview(ds_ext, p_tb_ext))
    fig_data(ds_train, ds_ext)
    stats = fig_qualitative(ds_ext, p_tb_ext, probs(rn, ds_ext))
    print("never-seen agreement counts:", stats)
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
