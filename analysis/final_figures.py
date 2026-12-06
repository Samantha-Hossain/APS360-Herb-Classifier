"""
final_figures.py  --  figures for the FINAL report (written to figures/final_*.png; the progress-report
figures fig_*.png are left untouched). Uses only saved results: no model is run and no evaluation is
repeated (the sealed sets were evaluated once by models/evaluate_final.py).

  final_models.png       architecture diagram (two-branch texture branch: multi-crop)
  final_data.png         one random image per herb: Roboflow training / personal training (white counter) / never seen
  final_qualitative.png  never-seen images chosen by a fixed rule (see fig_qualitative)
  final_perherb.png      never-seen recall per herb, Roboflow-only vs multi-source training (bay leaf = control)
  final_confusion.png    never-seen confusion matrices, two-branch and ResNet-18 3-seed ensembles

Usage (from the Project folder):  python analysis/final_figures.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import herbs_common as hc
import report_figures as rf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, W = rf.OUT, rf.W
C_RF, C_MS = "#257de0", "#f47230"          # categorical slots 1-2: Roboflow only / multi-source
INK, INK2, GRID = "#222222", "#666666", "#e3e3e3"
# Report names: "personal photos" = original photos (own_*, evaluation only, 2026-11-16; bay leaf taken by
# the student's parents on their phone) + additional photos (own2_*, 2026-12-02, split by surface).
SOURCE = {"own_final": "original photo", "web_final": "web image", "own2_test": "additional photo"}
ROBO, MULTI = {"res": ["resnet18"], "two": ["twobranch"]}, \
    {"res": ["resnet18_final", "resnet18_final_seed1", "resnet18_final_seed2"],
     "two": ["twobranch_multicrop_final", "twobranch_multicrop_final_seed1", "twobranch_multicrop_final_pat40_seed2"]}


def load_predictions():
    with open(hc.RESULTS / "final_eval_predictions.csv") as fh:
        return [r for r in csv.DictReader(fh) if r["set"] == "never_seen"]


def show(ax, rel_path):
    a = np.asarray(Image.open(hc.DATA / rel_path).convert("RGB"))
    ax.imshow(a[16:240, 16:240])   # centre 224x224 = what the models see
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def own2_train_on(surface):
    """Processed own2_train files whose original photo was taken on `surface` (Dataset/own_photos_2/settings.csv,
    labelled by hand: wood / white / black), mapped through Dataset/processed/manifest.csv."""
    with open(hc.DATA.parent / "own_photos_2" / "settings.csv") as fh:
        surf = {r["file"]: r["surface"] for r in csv.DictReader(fh)}
    with open(hc.DATA / "manifest.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "own2_train"]
    out = {}
    for r in rows:
        src = "/".join(Path(r["source_file"].replace("\\", "/")).parts[-2:])
        if surf.get(src) == surface:
            out.setdefault(r["class"], []).append(hc.DATA / r["file"].replace("\\", "/"))
    return out


def green_fraction(path):
    """Share of plant-green pixels in the centre 224x224 crop (G clearly above R and B)."""
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)[16:240, 16:240]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float(((g > r + 10) & (g > b + 10)).mean())


def fig_data(rows):
    """Row 1 Roboflow training (random), row 2 personal training photos (white-counter ones only, so the figure
    shows that the test background differs; the one with the most green pixels, because many loose-sprig photos
    show mostly counter), row 3 never seen (random, any source)."""
    rng = np.random.default_rng(7)
    white = own2_train_on("white")
    sources = [("Roboflow\n(training)", lambda c: sorted((hc.DATA / "train" / c).glob("*.jpg"))),
               ("Personal\n(training)", lambda c: sorted(white.get(c, []))),
               ("Never seen\n(test)", lambda c: [hc.DATA / r["file"] for r in rows if r["true"] == c])]
    # printed size (include without scaling): narrow enough to sit beside Table 1 in the report
    fig, axes = plt.subplots(3, 5, figsize=(2.05, 1.36))
    for r, (label, files) in enumerate(sources):
        for k, c in enumerate(hc.CLASSES):
            ax = axes[r, k]
            fs = files(c)
            if fs and r == 1:   # personal row: the photo where the herb fills most of the frame
                rng.integers(len(fs))   # keep the random draws of the other rows unchanged
                show(ax, Path(max(fs, key=green_fraction)).relative_to(hc.DATA))
            elif fs:
                show(ax, Path(fs[int(rng.integers(len(fs)))]).relative_to(hc.DATA))
            else:
                ax.axis("off")
                ax.text(0.5, 0.5, "no\npersonal\nphotos", ha="center", va="center", fontsize=3.9, color=INK2,
                        transform=ax.transAxes)
            if r == 0:
                ax.set_title(hc.NAMES[k].replace("Green onion", "Green\nonion"), fontsize=4.4, pad=1.5,
                             va="bottom", linespacing=1.0)
        axes[r, 0].text(-0.08, 0.5, label, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=4.4)
    plt.subplots_adjust(wspace=0.04, hspace=0.06)
    fig.savefig(OUT / "final_data.png", dpi=400, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def fig_qualitative(rows):
    """Selection rule (stated in the caption): on the 236 never-seen images, the FOUR most frequent
    confusions of the two-branch 3-seed ensemble, one random image each (seed 0), preceded by one random
    image that both ensembles classify correctly."""
    rng = np.random.default_rng(0)
    pairs = Counter((r["true"], r["two_ens_pred"]) for r in rows if r["true"] != r["two_ens_pred"])
    top = [p for p, _ in pairs.most_common(4)]
    right = [r for r in rows if r["true"] == r["two_ens_pred"] == r["res_ens_pred"]]
    pick = []
    for r in rng.permutation(len(right)):
        if right[r]["true"] not in [p["true"] for p in pick]:
            pick.append(right[r])
        if len(pick) == 1:
            break
    for t, p in top:
        cand = [r for r in rows if r["true"] == t and r["two_ens_pred"] == p]
        pick.append(cand[int(rng.integers(len(cand)))])

    name = dict(zip(hc.CLASSES, hc.NAMES))
    fig, axes = plt.subplots(1, len(pick), figsize=(W, 1.62))
    for ax, r in zip(axes, pick):
        show(ax, r["file"])
        ok = lambda k: "✓" if r[k] == r["true"] else "✗"
        conf = lambda k: f"{float(r[k]):.2f}".lstrip("0")
        ax.set_title(f"True: {name[r['true']]}\n({SOURCE[r['split']]})", fontsize=5.0, pad=2, color=INK,
                     linespacing=1.25)
        ax.text(0.5, -0.04, f"Ours: {name[r['two_ens_pred']]} {conf('two_ens_conf')} {ok('two_ens_pred')}\n"
                            f"ResNet: {name[r['res_ens_pred']]} {conf('res_ens_conf')} {ok('res_ens_pred')}",
                transform=ax.transAxes, ha="center", va="top", fontsize=4.6, linespacing=1.3, color=INK)
    plt.subplots_adjust(wspace=0.16)
    fig.savefig(OUT / "final_qualitative.png", dpi=400, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return {f"{t}->{p}": n for (t, p), n in pairs.most_common(4)}


def fig_perherb(per_model):
    """Never-seen recall per herb (mean over seeds): Roboflow-only vs multi-source training."""
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.55), sharey=True)
    x = np.arange(len(hc.NAMES))
    bw = 0.36
    for ax, (key, title) in zip(axes, [("two", "Two-branch CNN (ours)"), ("res", "ResNet-18 (fine-tuned)")]):
        for off, group, color, lab in [(-bw / 2 - 0.01, ROBO, C_RF, "Roboflow only"),
                                       (bw / 2 + 0.01, MULTI, C_MS, "+ personal training photos")]:
            rec = np.array([[per_model[n]["never_seen"]["per_class"][c]["recall"] for c in hc.NAMES]
                            for n in group[key]])
            ax.bar(x + off, rec.mean(0), bw, color=color, label=lab, zorder=2)
            if len(rec) > 1:
                ax.errorbar(x + off, rec.mean(0), yerr=rec.std(0, ddof=1), fmt="none", ecolor=INK,
                            elinewidth=0.6, capsize=1.2, zorder=3)
        ax.set_xticks(x, ["Basil", "Bay leaf\n(single-source)", "Dill", "Rosemary", "Green\nonion"], fontsize=5.8)
        ax.set_title(title, fontsize=6.8, color=INK, pad=3)
        ax.set_ylim(0, 1.0)
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.tick_params(axis="y", labelsize=5.8, length=0)
        ax.tick_params(axis="x", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
    axes[0].set_ylabel("Recall, never-seen\nimages (236)", fontsize=6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=5.8, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.07), handlelength=1.2, columnspacing=1.5)
    plt.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "final_perherb.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_confusion(per_model):
    fig, axes = plt.subplots(1, 2, figsize=(W * 0.72, 1.95))
    for ax, (key, title) in zip(axes, [("two_ens", "Two-branch CNN"), ("res_ens", "ResNet-18")]):
        m = per_model[key]["never_seen"]
        cm = np.array(m["confusion_matrix"])
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(hc.CLASSES)):
            for j in range(len(hc.CLASSES)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=5.2,
                            color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(hc.CLASSES)), hc.NAMES, rotation=40, ha="right", fontsize=5.2)
        ax.set_yticks(range(len(hc.CLASSES)), hc.NAMES if ax is axes[0] else [], fontsize=5.2)
        ax.tick_params(length=0)
        ax.set_xlabel("Predicted", fontsize=5.6, labelpad=1)
        ax.set_title(f"{title} (3-seed ensemble)\nmacro-F1 {m['macro_f1']:.2f}", fontsize=5.8, color=INK, pad=2)
    axes[0].set_ylabel("True", fontsize=5.6)
    plt.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "final_confusion.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def pick_examples(rows):
    """Same selection rule as fig_qualitative (seed 0): one random image both ensembles classify correctly,
    then one random image for each of the four most frequent two-branch confusions."""
    rng = np.random.default_rng(0)
    pairs = Counter((r["true"], r["two_ens_pred"]) for r in rows if r["true"] != r["two_ens_pred"])
    right = [r for r in rows if r["true"] == r["two_ens_pred"] == r["res_ens_pred"]]
    pick = [right[int(rng.permutation(len(right))[0])]]
    for t, p in [p for p, _ in pairs.most_common(4)]:
        cand = [r for r in rows if r["true"] == t and r["two_ens_pred"] == p]
        pick.append(cand[int(rng.integers(len(cand)))])
    return pick


def fig_never(rows, per_model):
    """Report Figure 4 in ONE image: never-seen confusion matrices of both 3-seed ensembles (left) and the
    five qualitative examples with predictions and confidences (right, 2x3 grid; the sixth cell is a key).
    Drawn at print size (5.5 in wide)."""
    name = dict(zip(hc.CLASSES, hc.NAMES))
    fig = plt.figure(figsize=(W, 2.1))
    outer = fig.add_gridspec(1, 2, width_ratios=[0.53, 0.47], wspace=0.06)
    left = outer[0].subgridspec(1, 2, wspace=0.06)
    right = outer[1].subgridspec(2, 3, wspace=0.14, hspace=0.62)

    for k, (key, title) in enumerate([("two_ens", "Two-branch CNN"), ("res_ens", "ResNet-18")]):
        ax = fig.add_subplot(left[k])
        m = per_model[key]["never_seen"]
        cm = np.array(m["confusion_matrix"])
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(hc.CLASSES)):
            for j in range(len(hc.CLASSES)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=4.6,
                            color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(hc.CLASSES)), hc.NAMES, rotation=45, ha="right", fontsize=4.6)
        ax.set_yticks(range(len(hc.CLASSES)), hc.NAMES if k == 0 else [], fontsize=4.6)
        ax.tick_params(length=0, pad=1.5)
        ax.set_xlabel("Predicted", fontsize=4.8, labelpad=1)
        if k == 0:
            ax.set_ylabel("True", fontsize=4.8, labelpad=1)
        ax.set_title(f"{title}\nmacro-F1 {m['macro_f1']:.2f}", fontsize=5.0, color=INK, pad=2, linespacing=1.2)

    for i, r in enumerate(pick_examples(rows)):
        ax = fig.add_subplot(right[i // 3, i % 3])
        show(ax, r["file"])
        ok = lambda k: "✓" if r[k] == r["true"] else "✗"
        conf = lambda k: f"{float(r[k]):.2f}".lstrip("0")
        ax.set_title(f"True: {name[r['true']]}\n({SOURCE[r['split']]})", fontsize=4.3, pad=1.5, color=INK,
                     linespacing=1.2)
        ax.text(0.5, -0.04, f"Ours: {name[r['two_ens_pred']]} {conf('two_ens_conf')} {ok('two_ens_pred')}\n"
                            f"ResNet: {name[r['res_ens_pred']]} {conf('res_ens_conf')} {ok('res_ens_pred')}",
                transform=ax.transAxes, ha="center", va="top", fontsize=4.0, linespacing=1.25, color=INK)
    key = fig.add_subplot(right[1, 2])
    key.axis("off")
    key.text(0.02, 0.5, "Ours = two-branch CNN\nResNet = ResNet-18\n(3-seed ensembles)\n\n"
                        "number = softmax\nconfidence\n✓ correct  ✗ wrong",
             transform=key.transAxes, ha="left", va="center", fontsize=4.2, color=INK2, linespacing=1.3)
    fig.savefig(OUT / "final_never.png", dpi=400, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def counts_table():
    """Table 1: Roboflow | personal photos (original + additional) | web images, from counts.csv.
    Personal Val = additional val + original dev half; Test = additional test + original final half
    (the dev halves are used for model selection, the final halves only in the one test run)."""
    with open(hc.DATA / "counts.csv") as fh:
        rows = {r["class"]: r for r in csv.DictReader(fh)}

    def cols(r):
        i = lambda k: int(r[k])
        return [i("cleaned"), i("used"), i("train"), i("val"), i("test"), i("own2_train"),
                i("own2_val") + i("own_dev"), i("own2_test") + i("own_final"), i("web_dev"), i("web_final")]

    nl = " \\\\"
    lines = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
             r" & \multicolumn{5}{c}{Roboflow data} & \multicolumn{3}{c}{Personal photos} & "
             r"\multicolumn{2}{c}{Web images}" + nl,
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
             "Herb & Raw & Used & Train & Val & Test & Train & Val & Test & Val & Test" + nl, r"\midrule"]
    for c, n in zip(hc.CLASSES, hc.NAMES):
        lines.append(f"{n} & " + " & ".join(f"{v:,}" for v in cols(rows[c])) + nl)
    lines += [r"\midrule", "Total & " + " & ".join(f"{v:,}" for v in cols(rows["total"])) + nl,
              r"\bottomrule", r"\end{tabular}"]
    (hc.RESULTS / "final_counts_table.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    counts_table()
    rows = load_predictions()
    per_model = json.loads((hc.RESULTS / "final_eval.json").read_text())["per_model"]
    rf.fig_models(multicrop=True, out="final_models.png")
    fig_data(rows)
    print("qualitative: most frequent two-branch confusions", fig_qualitative(rows))
    fig_perherb(per_model)
    fig_confusion(per_model)
    fig_never(rows, per_model)
    print(f"Wrote figures/final_*.png")


if __name__ == "__main__":
    main()
