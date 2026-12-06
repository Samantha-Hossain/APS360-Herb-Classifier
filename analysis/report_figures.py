"""
report_figures.py  --  compact figures for the progress report (written to figures/).
All figures are drawn at the report's text width (5.5 in), so font sizes are true sizes.

  fig_overview.png     input photo -> classifier -> 5 class probabilities (project description)
  fig_models.png       HOG+SVM, ResNet-18 and two-branch CNN with input sizes and feature shapes
  fig_data.png         one cleaned training image per class vs one never-seen (own/web) image per class
  fig_qualitative.png  never-seen images: true label, two-branch CNN prediction, ResNet-18 prediction

Needs results/twobranch.pt and results/resnet18.pt (from the training scripts).
Usage (from the Project folder):  python analysis/report_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))   # model code lives in models/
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


def fig_models(multicrop=False, out="fig_models.png"):
    """multicrop=True: final-report version (texture branch on 128x128 crops: 1 random position in
    training, centre + 4 corners averaged at evaluation)."""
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
    box(ax, 17, yt, 14, hb, "128×128×3 crops\n×5 (train: ×1)\nleaf texture" if multicrop
        else "Centre crop\n128×128×3\n(leaf texture)", C_TEX, fs=5.3 if multicrop else 5.9)
    box(ax, 17, yg, 14, hb, "Whole image\nto 64×64×3\nbundle shape" if multicrop
        else "Whole image\nto 64×64×3\n(bundle shape)", C_GLOB, fs=5.3 if multicrop else 5.9)
    arrow(ax, 14, ym + h / 2, 17, yt + hb / 2)
    arrow(ax, 14, ym + h / 2, 17, yg + hb / 2)
    box(ax, 34, yt, 26, hb, "Texture branch: 4 blocks*\n64²×32 → 32²×64\n→ 16²×128 → 8²×128", C_TEX)
    box(ax, 34, yg, 26, hb, "Global branch: 3 blocks*\n32²×32 → 16²×64\n→ 8²×128", C_GLOB)
    arrow(ax, 31, yt + hb / 2, 34, yt + hb / 2)
    arrow(ax, 31, yg + hb / 2, 34, yg + hb / 2)
    box(ax, 63, yt + 1, 11, h, "Avg pool,\ncrop mean\n128-d" if multicrop else "Avg pool\n128-d", C_TEX,
        fs=5.4 if multicrop else 5.9)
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
    fig.savefig(OUT / out, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Figure 1 photos: one real kitchen/garden photo per herb from the never-seen DEV halves
# (own photos and web images; the sealed *_final halves are never used).
OVERVIEW_PICKS = [("web_dev", "basil", 2), ("own_dev", "bay_leaf", 0), ("web_dev", "dill", 0),
                  ("web_dev", "rosemary", 1), ("own_dev", "green_onion", 4)]


def fig_overview():
    """Herb lineup: the five herbs in real settings, plus a one-line input -> output strip."""
    from PIL import Image
    fig = plt.figure(figsize=(W, 1.95))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 0.58], wspace=0.06, hspace=0.38)
    for k, (split, cls, idx) in enumerate(OVERVIEW_PICKS):
        im = Image.open(hc.DATA / split / cls / f"{cls}_{idx:03d}.jpg")
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(np.asarray(im)[16:240, 16:240])
        ax.axis("off")
        ax.text(0.5, -0.05, hc.NAMES[hc.CLASSES.index(cls)], transform=ax.transAxes, ha="center", va="top",
                fontsize=7.5, fontweight="bold")
    # simplified two-branch CNN: input -> texture branch / global branch -> fuse -> output
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 25)
    ax.add_patch(FancyBboxPatch((19.5, 0), 60.5, 25, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="#f6f1f8", ec="#9b7fab", lw=0.8, ls="--"))
    ax.text(49.75, 21.5, "Two-branch CNN", ha="center", va="center", fontsize=6.8, fontweight="bold",
            color="#5c3d6e")
    box(ax, 0, 5, 16, 11.5, "Input photo\n224×224×3", C_IN, fs=5.9, r=1.2)
    box(ax, 22, 11, 43, 6.5, "Texture branch: centre crop (leaf detail)", C_TEX, fs=5.7, r=1.2)
    box(ax, 22, 2, 43, 6.5, "Global branch: whole image (bundle shape)", C_GLOB, fs=5.7, r=1.2)
    box(ax, 68.5, 6.5, 9.5, 8.5, "Fuse", C_FUSE, fs=6.2, bold=True, r=1.2)
    box(ax, 84, 5, 16, 11.5, "Output: one of\nthe five herbs", C_FUSE, fs=5.9, r=1.2)
    arrow(ax, 16, 10.75, 22, 14.25, lw=0.9)
    arrow(ax, 16, 10.75, 22, 5.25, lw=0.9)
    arrow(ax, 65, 14.25, 68.5, 12.5, lw=0.9)
    arrow(ax, 65, 5.25, 68.5, 9, lw=0.9)
    arrow(ax, 78, 10.75, 84, 10.75, lw=0.9)
    fig.savefig(OUT / "fig_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_overview_row():
    """Final-report Figure 1 (one row, drawn at print size): small herb lineup left, two-branch CNN (the
    emphasis) right. Same photos as fig_overview(); written to final_overview.png so the progress-report
    figure is unchanged."""
    from PIL import Image
    H, s, gap = 0.78, 0.39, 0.05                       # inches: figure height, photo size, gap
    y0 = (H - s - 0.11) / 2 + 0.11                     # photos + labels centred vertically
    fig = plt.figure(figsize=(W, H))
    for k, (split, cls, idx) in enumerate(OVERVIEW_PICKS):
        im = Image.open(hc.DATA / split / cls / f"{cls}_{idx:03d}.jpg")
        ax = fig.add_axes([(k * (s + gap)) / W, y0 / H, s / W, s / H])
        ax.imshow(np.asarray(im)[16:240, 16:240])
        ax.axis("off")
        ax.text(0.5, -0.05, hc.NAMES[hc.CLASSES.index(cls)], transform=ax.transAxes, ha="center", va="top",
                fontsize=4.8, fontweight="bold")
    x0 = 5 * (s + gap) + 0.10                           # pipeline (most of the width) right of the photos
    ax = fig.add_axes([x0 / W, 0, (W - x0) / W, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.add_patch(FancyBboxPatch((20.5, 0.5), 54, 29, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="#f6f1f8", ec="#9b7fab", lw=0.8, ls="--"))
    ax.text(47.5, 26.3, "Two-branch CNN", ha="center", va="center", fontsize=7, fontweight="bold",
            color="#5c3d6e")
    box(ax, 0, 9, 18.5, 11, "Input photo\n224×224×3", C_IN, fs=6.2, r=1.2)
    box(ax, 23, 13, 34, 10, "Texture branch\n(leaf detail)", C_TEX, fs=6.4, r=1.2)
    box(ax, 23, 1.8, 34, 10, "Global branch\n(bundle shape)", C_GLOB, fs=6.4, r=1.2)
    box(ax, 61, 8.5, 11, 12, "Fuse", C_FUSE, fs=6.6, bold=True, r=1.2)
    box(ax, 78.5, 9, 21.5, 11, "Output: one of\nthe five herbs", C_FUSE, fs=6.2, r=1.2)
    arrow(ax, 18.5, 14.5, 23, 18, lw=0.8)
    arrow(ax, 18.5, 14.5, 23, 6.8, lw=0.8)
    arrow(ax, 57, 18, 61, 16.5, lw=0.8)
    arrow(ax, 57, 6.8, 61, 12.5, lw=0.8)
    arrow(ax, 72, 14.5, 78.5, 14.5, lw=0.8)
    fig.savefig(OUT / "final_overview.png", dpi=400, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def fig_data(ds_train, ds_ext):
    rng = np.random.default_rng(7)
    # drawn at its printed size (included without scaling), so 5.5 pt here = 5.5 pt in the PDF
    fig, axes = plt.subplots(2, 5, figsize=(2.95, 1.25))
    for k in range(len(hc.CLASSES)):
        for r, ds in enumerate((ds_train, ds_ext)):
            idx = np.flatnonzero(np.array(ds.labels) == k)
            ax = axes[r, k]
            ax.axis("off")
            if len(idx):
                ax.imshow(img(ds.images[int(rng.choice(idx))], crop=False))
            if r == 0:
                ax.set_title(hc.NAMES[k], fontsize=5.2, pad=2)
    axes[0, 0].text(-0.08, 0.5, "Roboflow\n(train)", transform=axes[0, 0].transAxes, ha="right", va="center",
                    fontsize=5.2)
    axes[1, 0].text(-0.08, 0.5, "Personal /\nweb photos\n(never seen)", transform=axes[1, 0].transAxes,
                    ha="right", va="center", fontsize=5.2)
    plt.subplots_adjust(wspace=0.04, hspace=0.06)
    fig.savefig(OUT / "fig_data.png", dpi=400, bbox_inches="tight", pad_inches=0.01)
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
    # drawn at its printed size (included without scaling)
    fig, axes = plt.subplots(1, len(pick), figsize=(3.7, 1.2))
    for ax, i in zip(np.atleast_1d(axes), pick):
        ax.imshow(img(ds_ext.images[i]))
        ax.axis("off")
        mark = lambda p: "✓" if p == y[i] else "✗"
        ax.set_title(f"True: {hc.NAMES[y[i]]}\n2-branch: {hc.NAMES[tb[i]]} {mark(tb[i])}\n"
                     f"ResNet: {hc.NAMES[rn[i]]} {mark(rn[i])}", fontsize=5, linespacing=1.2, pad=2)
    plt.subplots_adjust(wspace=0.06)
    fig.savefig(OUT / "fig_qualitative.png", dpi=400, bbox_inches="tight", pad_inches=0.01)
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
    fig_overview()
    fig_overview_row()
    fig_data(ds_train, ds_ext)
    stats = fig_qualitative(ds_ext, p_tb_ext, probs(rn, ds_ext))
    print("never-seen agreement counts:", stats)
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
