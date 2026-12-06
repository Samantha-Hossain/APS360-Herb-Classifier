"""
baseline_hog_svm.py  --  Baseline 1: HOG features + linear SVM (no deep learning).

Pipeline (everything seeded / deterministic):
  1. Read Dataset/processed/{train,val,test,own_dev}/<class>/*.jpg   (own_final is SEALED, never read)
  2. Each image -> grayscale -> resize to 128x128 -> HOG descriptor
        9 orientation bins, 8x8-pixel cells, 2x2-cell blocks, L2-Hys block norm
        -> 15 x 15 blocks x 4 cells x 9 bins = 8,100 features per image
  3. Standardise features (mean/std fitted on TRAIN only).
  4. Linear SVM (one-vs-rest, class_weight="balanced" because dill/bay leaf are smaller).
     C is chosen from C_GRID by VALIDATION macro-F1; test and own_dev are never used for tuning.
  5. Report accuracy + macro-F1 on every split, per-class precision/recall/F1,
     confusion matrices and a grid of misclassified images.

Outputs (results/):
  hog_svm.json               all numbers (settings, C sweep, metrics per split, confusion matrices)
  hog_svm_confusion.png      confusion matrices for test and own_dev
  hog_svm_errors.png         misclassified TEST images ("true -> predicted")
  hog_svm_errors_own_dev.png misclassified OWN-PHOTO images
  hog_example.png            one training image per class next to its HOG visualisation (for the diagram)

Protocol (--protocol): "final" (default) also trains on the new-photo *_train splits and chooses C on
the mean of Roboflow-val and new-source-val (new *_val + own_dev + web_dev) macro-F1 -> results/hog_svm_final*.
"progress" reproduces the progress-report baseline -> results/hog_svm*.

Usage (from the Project folder):
    python models/baseline_hog_svm.py
Needs: numpy, pillow, matplotlib, scikit-learn, scikit-image
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------- settings -----------------------------
CLASSES = ["basil", "bay_leaf", "dill", "rosemary", "green_onion"]
NAMES = ["Basil", "Bay leaf", "Dill", "Rosemary", "Green onion"]
SPLITS = ["train", "val", "test", "own_dev", "web_dev"]   # *_final deliberately absent (sealed)
EXTERNAL = ("own_dev", "web_dev")                          # also reported combined as "external_dev"
IMG = 128
HOG_KW = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1]   # 8,100 features > ~1,300 images, so small C (strong regularisation) matters
SEED = 42
MAX_ITER = 10000
# --------------------------------------------------------------------


def load_split(root, split):
    paths, y = [], []
    for k, c in enumerate(CLASSES):
        files = sorted((root / split / c).glob("*.jpg"))
        paths += files
        y += [k] * len(files)
    return paths, np.array(y, dtype=int)


def gray(path):
    im = Image.open(path).convert("L").resize((IMG, IMG), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def hog_features(paths):
    feats = [hog(gray(p), feature_vector=True, **HOG_KW) for p in paths]
    return np.stack(feats).astype(np.float32) if feats else np.zeros((0, 0), np.float32)


def make_model(C):
    return make_pipeline(StandardScaler(),
                         LinearSVC(C=C, class_weight="balanced", dual=True, max_iter=MAX_ITER, random_state=SEED))


def evaluate(model, X, y):
    if len(y) == 0:
        return None, None
    pred = model.predict(X)
    rep = classification_report(y, pred, labels=range(len(CLASSES)), target_names=NAMES,
                                output_dict=True, zero_division=0)
    present = sorted(set(y.tolist()))   # macro-F1 averages only classes that occur in this split
    m = {
        "n": int(len(y)),
        "classes_present": [NAMES[k] for k in present],
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=present, zero_division=0)),
        "per_class": {n: {k: float(rep[n][k]) for k in ("precision", "recall", "f1-score", "support")}
                      for n in NAMES},
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist(),
    }
    return m, pred


def plot_confusions(metrics, out):
    shown = [s for s in ("test", "external_dev") if metrics.get(s)]
    if not shown:
        return
    fig, axes = plt.subplots(1, len(shown), figsize=(5.2 * len(shown), 4.6))
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, shown):
        cm = np.array(metrics[s]["confusion_matrix"])
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if norm[i, j] > 0.6 else "black", fontsize=10)
        ax.set_xticks(range(len(CLASSES)), NAMES, rotation=35, ha="right")
        ax.set_yticks(range(len(CLASSES)), NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        label = "Test" if s == "test" else "Own + web images (dev)"
        ax.set_title(f"{label}: acc {metrics[s]['accuracy']:.2f}, macro-F1 {metrics[s]['macro_f1']:.2f}", fontsize=10)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_errors(paths, y, pred, out, title, n=12):
    wrong = [i for i in range(len(y)) if y[i] != pred[i]]
    if not wrong:
        print(f"  (no misclassified images for {title})")
        return
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(wrong, size=min(n, len(wrong)), replace=False))
    cols = 6
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.5))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, pick):
        ax.imshow(Image.open(paths[i]))
        ax.set_title(f"{NAMES[y[i]]}\n-> {NAMES[pred[i]]}", fontsize=8)
    fig.suptitle(f"{title}: {len(wrong)} of {len(y)} misclassified (true -> predicted)", fontsize=10)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_hog_example(paths, y, out):
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(2.2 * len(CLASSES), 4.6))
    for k in range(len(CLASSES)):
        idx = int(np.flatnonzero(y == k)[0])
        g = gray(paths[idx])
        _, vis = hog(g, visualize=True, **HOG_KW)
        axes[0, k].imshow(g, cmap="gray")
        axes[1, k].imshow(vis / (vis.max() + 1e-8), cmap="gray")
        axes[0, k].set_title(NAMES[k], fontsize=10)
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    axes[0, 0].text(-0.08, 0.5, "128x128\ngray", transform=axes[0, 0].transAxes, ha="right", va="center", fontsize=9)
    axes[1, 0].text(-0.08, 0.5, "HOG", transform=axes[1, 0].transAxes, ha="right", va="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def macro_f1_present(y, pred):
    return float(f1_score(y, pred, average="macro", labels=sorted(set(y.tolist())), zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--protocol", choices=["final", "progress"], default="final",
                    help="final = train on Roboflow + new-photo *_train splits, choose C on the mean of Roboflow-val "
                         "and new-source-val macro-F1 (results/hog_svm_final*); progress = progress-report setup")
    args = ap.parse_args()
    project = Path(args.project)
    data, out = project / "Dataset" / "processed", project / "results"
    out.mkdir(exist_ok=True)
    t0 = time.time()
    final = args.protocol == "final"
    found = sorted(p.name for p in data.iterdir() if p.is_dir()) if data.is_dir() else []
    new_train = [s for s in found if s.endswith("_train")] if final else []
    new_val = [s for s in found if s.endswith("_val")]
    load = ["train"] + new_train + SPLITS[1:] + new_val   # never *_final / *_test (sealed)

    paths, X, y = {}, {}, {}
    for s in load:
        paths[s], y[s] = load_split(data, s)
        if s == "train" and len(y[s]) == 0:
            raise SystemExit(f"No training images in {data / 'train'}. Run data_processing/build_dataset.py first.")
        X[s] = hog_features(paths[s])
        print(f"{s:<12} {len(y[s]):>5} images  " + "  ".join(f"{n}={int((y[s] == k).sum())}" for k, n in enumerate(CLASSES)))
    roboflow_train = {k: v["train"] for k, v in (("paths", paths), ("X", X), ("y", y))}
    for s in new_train:   # multi-source training set
        paths["train"] = paths["train"] + paths[s]
        X["train"] = np.concatenate([X["train"], X[s]]) if len(y[s]) else X["train"]
        y["train"] = np.concatenate([y["train"], y[s]])
    ext_val = [s for s in new_val + list(EXTERNAL) if len(y[s])] if final else []
    if ext_val:
        paths["ext_val"] = sum((paths[s] for s in ext_val), [])
        X["ext_val"] = np.concatenate([X[s] for s in ext_val])
        y["ext_val"] = np.concatenate([y[s] for s in ext_val])
    elif final:
        raise SystemExit("protocol 'final' needs new-source validation images (own_dev/web_dev or *_val).")
    n_feat = X["train"].shape[1]
    print(f"Protocol {args.protocol}: training on {'+'.join(['train'] + new_train)} ({len(y['train'])} images); "
          f"HOG features per image: {n_feat}   ({time.time() - t0:.0f}s)\n")

    # ---- choose C on validation macro-F1 ----
    sweep, best = [], None
    for C in C_GRID:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            model = make_model(C).fit(X["train"], y["train"])
        converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)
        tr = f1_score(y["train"], model.predict(X["train"]), average="macro")
        va = f1_score(y["val"], model.predict(X["val"]), average="macro")
        row = {"C": C, "train_macro_f1": float(tr), "val_macro_f1": float(va), "converged": converged}
        score, ext_txt = va, ""
        if ext_val:
            ev = macro_f1_present(y["ext_val"], model.predict(X["ext_val"]))
            score = (va + ev) / 2
            row.update(ext_val_macro_f1=ev, select_score=score)
            ext_txt = f"   ext_val macro-F1 {ev:.3f} -> score {score:.3f}"
        sweep.append(row)
        print(f"C={C:<6}  train macro-F1 {tr:.3f}   val macro-F1 {va:.3f}{ext_txt}" + ("" if converged else "   (not converged)"))
        if best is None or score > best[1] + 1e-9:   # ties keep the smaller (simpler) C
            best = (C, score, model)
    C_best, _, model = best
    selection = "mean of Roboflow val and ext_val macro-F1" if ext_val else "validation macro-F1"
    print(f"\nChosen C = {C_best} (best {selection})\n")

    # ---- evaluate ----
    ext = [s for s in EXTERNAL if len(y[s])]
    paths["external_dev"] = sum((paths[s] for s in ext), [])
    y["external_dev"] = np.concatenate([y[s] for s in ext]) if ext else np.zeros(0, int)
    X["external_dev"] = np.concatenate([X[s] for s in ext]) if ext else X["test"][:0]
    report_splits = SPLITS + ["external_dev"] + new_val + (["ext_val"] if ext_val else [])

    metrics, preds = {}, {}
    for s in report_splits:
        metrics[s], preds[s] = evaluate(model, X[s], y[s])
    print(f"{'split':<13}{'n':>6}{'accuracy':>10}{'macro-F1':>10}")
    for s in report_splits:
        if metrics[s]:
            print(f"{s:<13}{metrics[s]['n']:>6}{metrics[s]['accuracy']:>10.3f}{metrics[s]['macro_f1']:>10.3f}")
    for s in ("test", "own_dev", "web_dev"):
        if metrics[s]:
            print(f"\nPer-class results on {s}:")
            present = sorted(set(y[s].tolist()))
            print(classification_report(y[s], preds[s], labels=present, target_names=[NAMES[k] for k in present],
                                        digits=3, zero_division=0))

    # ---- save ----
    name = "hog_svm_final" if final else "hog_svm"
    result = {
        "model": "HOG + linear SVM" + (", multi-source" if final else ""),
        "settings": {"image_size": IMG, "grayscale": True, "hog": {k: list(v) if isinstance(v, tuple) else v
                                                                    for k, v in HOG_KW.items()},
                     "n_features": int(n_feat), "standardised": True, "class_weight": "balanced",
                     "C_grid": C_GRID, "C_chosen": C_best, "selection": selection, "seed": SEED,
                     "protocol": args.protocol, "train_splits": ["train"] + new_train, "ext_val_splits": ext_val},
        "c_sweep": sweep,
        "metrics": metrics,
        "classes": NAMES,
    }
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    plot_confusions(metrics, out / f"{name}_confusion.png")
    plot_errors(paths["test"], y["test"], preds["test"], out / f"{name}_errors.png", "HOG+SVM, test set")
    if metrics["external_dev"]:
        plot_errors(paths["external_dev"], y["external_dev"], preds["external_dev"],
                    out / f"{name}_errors_external.png", "HOG+SVM, own + web images (dev)")
    if not final:
        plot_hog_example(roboflow_train["paths"], roboflow_train["y"], out / "hog_example.png")
    print(f"Saved results to {out}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
