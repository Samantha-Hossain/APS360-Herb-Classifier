"""
herbs_common.py  --  shared code for the CNN models (ResNet-18 baseline and the two-branch CNN).

  * Data: reads Dataset/processed/<split>/<class>/*.jpg (256x256) into memory once.
      train : random rotation (+-20 deg), random 224x224 crop, horizontal flip,
              brightness/contrast jitter (+-20%)        -- on the fly, nothing saved to disk
      eval  : centre 224x224 crop
      both  : ImageNet mean/std normalisation
  * Loss: cross-entropy with class weights n / (K * n_class) (dill and bay leaf are smaller classes).
  * Two protocols (--protocol in the training scripts):
      progress : train on the Roboflow train split; keep the epoch with the best Roboflow
                 validation macro-F1 (the progress-report models).
      final    : train on the Roboflow train split + every new-photo *_train split (multi-source);
                 keep the epoch with the best MEAN of two validation macro-F1s:
                   (a) Roboflow val, (b) "ext_val" = new-photo *_val splits + own_dev + web_dev
                 (new sources; equal weight so the large, easy Roboflow val does not dominate).
                 Result files get the suffix "_final", so the progress-report results stay intact.
  * Evaluation on train (no augmentation), val, test, own_dev, web_dev, external_dev (= own_dev +
    web_dev), each new *_val split and ext_val.
  * SEALED sets (own_final, web_final, every new *_test split) are never loaded here: HerbImages
    refuses them unless allow_sealed=True (only for the one final evaluation).
  * Outputs in results/: <name>.json, <name>_curves.png, <name>_confusion.png,
    <name>_errors.png, <name>_errors_external.png, <name>.pt (best weights).
"""
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms import v2
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["basil", "bay_leaf", "dill", "rosemary", "green_onion"]
NAMES = ["Basil", "Bay leaf", "Dill", "Rosemary", "Green onion"]
PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "Dataset" / "processed"
RESULTS = PROJECT / "results"
EVAL_SPLITS = ["val", "test", "own_dev", "web_dev"]
EXTERNAL = ("own_dev", "web_dev")
PROTOCOLS = ("final", "progress")


def is_sealed(split):
    return split in ("own_final", "web_final") or (split.endswith("_test") and split != "test")


def new_splits(data=DATA, kind="train"):
    """Names of the new-photo splits of one kind (e.g. own2_train, family_train) that exist."""
    d = Path(data)
    return sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.endswith(f"_{kind}")) if d.is_dir() else []
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CROP = 224
SEED = 42

TRAIN_TF = v2.Compose([
    v2.RandomRotation(20),
    v2.RandomCrop(CROP),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])
# "strong" augmentation (--aug strong): aimed at the source shortcut (camera, framing, colour cast).
# Random zoom/aspect crops change framing and scale; hue/saturation/greyscale change colour cast;
# blur changes sharpness/camera quality.
TRAIN_TF_STRONG = v2.Compose([
    v2.RandomRotation(20),
    v2.RandomResizedCrop(CROP, scale=(0.35, 1.0), ratio=(0.75, 1.333), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    v2.RandomGrayscale(p=0.1),
    v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])
EVAL_TF = v2.Compose([
    v2.CenterCrop(CROP),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_auto():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HerbImages(Dataset):
    """All images of the given split(s), decoded once and kept in memory as uint8 tensors."""

    def __init__(self, splits, train=False, data=DATA, aug="standard", allow_sealed=False):
        splits = [splits] if isinstance(splits, str) else list(splits)
        sealed = [s for s in splits if is_sealed(s)]
        if sealed and not allow_sealed:
            raise RuntimeError(f"{sealed} are sealed test sets: they are only loaded by the one final evaluation.")
        self.splits = splits
        self.paths, self.labels = [], []
        for s in splits:
            for k, c in enumerate(CLASSES):
                files = sorted((Path(data) / s / c).glob("*.jpg"))
                self.paths += files
                self.labels += [k] * len(files)
        self.images = [read_image(str(p), mode=ImageReadMode.RGB) for p in self.paths]
        self.tf = (TRAIN_TF_STRONG if aug == "strong" else TRAIN_TF) if train else EVAL_TF

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.tf(self.images[i]), self.labels[i]


def make_loaders(batch=32, data=DATA, aug="standard", seed=SEED, protocol="progress"):
    """protocol "final": train also on the new *_train splits and build the "ext_val" loader used for
    model selection (see the module docstring). Returns {name: DataLoader}."""
    assert protocol in PROTOCOLS
    g = torch.Generator().manual_seed(seed)
    train_splits = ["train"] + (new_splits(data, "train") if protocol == "final" else [])
    train = HerbImages(train_splits, train=True, data=data, aug=aug)
    loaders = {"train": DataLoader(train, batch_size=batch, shuffle=True, generator=g)}
    new_val = new_splits(data, "val")
    for s in EVAL_SPLITS + new_val:
        ds = HerbImages(s, data=data)
        if len(ds):
            loaders[s] = DataLoader(ds, batch_size=64)
    ext = [s for s in EXTERNAL if s in loaders]
    if ext:
        loaders["external_dev"] = DataLoader(HerbImages(ext, data=data), batch_size=64)
    if protocol == "final":
        ext_val = [s for s in new_val + list(EXTERNAL) if s in loaders]
        if not ext_val:
            raise SystemExit("protocol 'final' needs new-source validation images (own_dev/web_dev or *_val).")
        loaders["ext_val"] = DataLoader(HerbImages(ext_val, data=data), batch_size=64)
    counts = " ".join(f"{k}={len(v.dataset)}" for k, v in loaders.items())
    print(f"Protocol {protocol}: training on {'+'.join(train_splits)}")
    print(f"Images loaded: {counts}")
    return loaders


def selection_info(loaders):
    """How the epoch / hyperparameter is selected with these loaders (stored in the result json)."""
    if "ext_val" in loaders:
        return {"selection": "mean of Roboflow val macro-F1 and ext_val macro-F1",
                "train_splits": loaders["train"].dataset.splits, "ext_val_splits": loaders["ext_val"].dataset.splits}
    return {"selection": "Roboflow val macro-F1", "train_splits": loaders["train"].dataset.splits}


def class_weights(labels):
    counts = np.bincount(np.asarray(labels), minlength=len(CLASSES)).astype(np.float64)
    w = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


@torch.inference_mode()
def predict(model, loader, device, criterion=None):
    model.eval()
    ys, ps, loss_sum = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        if criterion is not None:
            loss_sum += criterion(out, y).item() * len(y)
        ys.append(y.cpu())
        ps.append(out.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y, p, loss_sum / max(len(y), 1)


def macro_f1(y, p):
    present = sorted(set(np.asarray(y).tolist()))   # only classes that occur in this split
    return float(f1_score(y, p, average="macro", labels=present, zero_division=0))


def split_metrics(y, p):
    present = sorted(set(y.tolist()))
    rep = classification_report(y, p, labels=range(len(CLASSES)), target_names=NAMES,
                                output_dict=True, zero_division=0)
    return {
        "n": int(len(y)),
        "classes_present": [NAMES[k] for k in present],
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": macro_f1(y, p),
        "per_class": {n: {k: float(rep[n][k]) for k in ("precision", "recall", "f1-score", "support")}
                      for n in NAMES},
        "confusion_matrix": confusion_matrix(y, p, labels=range(len(CLASSES))).tolist(),
    }


def fit(model, loaders, criterion, optimizer, epochs, device, history, best, phase,
        scheduler=None, patience=None, set_train_mode=None):
    """Train for up to `epochs`; keeps the weights of the best selection score in `best`
    (Roboflow val macro-F1, or its mean with ext_val macro-F1 when an "ext_val" loader exists).
    `history` (list) and `best` (dict) are shared across phases."""
    bad = 0
    for _ in range(epochs):
        t0 = time.time()
        (set_train_mode or (lambda m: m.train()))(model)
        n, loss_sum, ys, ps = 0, 0.0, [], []
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
            ys.append(y.cpu())
            ps.append(out.argmax(1).detach().cpu())
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        ty, tp = torch.cat(ys).numpy(), torch.cat(ps).numpy()
        vy, vp, vloss = predict(model, loaders["val"], device, criterion)
        rec = {"epoch": len(history) + 1, "phase": phase, "lr": lr,
               "train_loss": loss_sum / n, "train_acc": float(accuracy_score(ty, tp)), "train_f1": macro_f1(ty, tp),
               "val_loss": vloss, "val_acc": float(accuracy_score(vy, vp)), "val_f1": macro_f1(vy, vp)}
        ext_txt = ""
        if "ext_val" in loaders:
            ey, ep, eloss = predict(model, loaders["ext_val"], device, criterion)
            rec.update(ext_val_loss=eloss, ext_val_acc=float(accuracy_score(ey, ep)), ext_val_f1=macro_f1(ey, ep))
            rec["select_score"] = (rec["val_f1"] + rec["ext_val_f1"]) / 2
            ext_txt = f" | ext_val F1 {rec['ext_val_f1']:.3f} -> score {rec['select_score']:.3f}"
        else:
            rec["select_score"] = rec["val_f1"]
        rec["seconds"] = time.time() - t0
        history.append(rec)
        improved = rec["select_score"] > best["f1"] + 1e-6
        if improved:
            best.update(f1=rec["select_score"], epoch=rec["epoch"], state=copy.deepcopy(model.state_dict()))
            bad = 0
        else:
            bad += 1
        print(f"[{phase}] epoch {rec['epoch']:>3}  train loss {rec['train_loss']:.3f} F1 {rec['train_f1']:.3f} | "
              f"val loss {rec['val_loss']:.3f} acc {rec['val_acc']:.3f} F1 {rec['val_f1']:.3f}{ext_txt}"
              f"{'  *best*' if improved else ''}   ({rec['seconds']:.0f}s)", flush=True)
        if patience and bad >= patience:
            print(f"[{phase}] early stop: no improvement of the selection score for {patience} epochs")
            break
    return best


# ------------------------------- outputs -------------------------------
def _img(t):
    return t.permute(1, 2, 0).numpy()


def plot_curves(history, best_epoch, title, out):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, lab in [(axes[0], "loss", "Loss (class-weighted CE)"), (axes[1], "f1", "Macro-F1")]:
        ax.plot(ep, [h[f"train_{key}"] for h in history], "o-", ms=3, label="train (augmented)")
        ax.plot(ep, [h[f"val_{key}"] for h in history], "s-", ms=3, label="validation (Roboflow)")
        if f"ext_val_{key}" in history[0]:
            ax.plot(ep, [h[f"ext_val_{key}"] for h in history], "^-", ms=3, label="validation (new sources)")
        ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch ({best_epoch})")
        phases = [h["phase"] for h in history]
        for i in range(1, len(phases)):
            if phases[i] != phases[i - 1]:
                ax.axvline(ep[i] - 0.5, color="tab:red", ls=":", lw=1, label=f"start {phases[i]}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(metrics, title, out):
    shown = ["test"] + (["ext_val"] if "ext_val" in metrics else ["external_dev"] if "external_dev" in metrics else [])
    shown = [s for s in shown if s in metrics]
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
        lab = {"test": "Test", "ext_val": "New-source validation"}.get(s, "Own + web images (dev)")
        ax.set_title(f"{lab}: acc {metrics[s]['accuracy']:.2f}, macro-F1 {metrics[s]['macro_f1']:.2f}", fontsize=10)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_errors(dataset, y, p, title, out, n=12):
    wrong = np.flatnonzero(y != p)
    if len(wrong) == 0:
        print(f"  (no misclassified images: {title})")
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
        ax.imshow(_img(dataset.images[i]))
        ax.set_title(f"{NAMES[y[i]]}\n-> {NAMES[p[i]]}", fontsize=8)
    fig.suptitle(f"{title}: {len(wrong)} of {len(y)} misclassified (true -> predicted)", fontsize=10)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def finish(name, label, model, best, history, loaders, criterion, device, settings, extra=None):
    """Restore the best weights, evaluate every split, save json + figures + weights."""
    RESULTS.mkdir(exist_ok=True)
    model.load_state_dict(best["state"])
    torch.save(best["state"], RESULTS / f"{name}.pt")
    metrics, preds = {}, {}
    extra_val = [s for s in loaders if s.endswith("_val") and s != "ext_val"]
    for s in ["train"] + EVAL_SPLITS + ["external_dev"] + extra_val + ["ext_val"]:
        if s not in loaders:
            continue
        loader = loaders[s]
        if s == "train":   # evaluate train WITHOUT augmentation (all training splits)
            ds = HerbImages(loaders["train"].dataset.splits)
            loader = DataLoader(ds, batch_size=64)
        y, p, _ = predict(model, loader, device, criterion)
        metrics[s] = split_metrics(y, p)
        preds[s] = (y, p)

    sel = selection_info(loaders)
    print(f"\n{label}: best epoch {best['epoch']} (selection score {best['f1']:.3f} = {sel['selection']})")
    print(f"{'split':<13}{'n':>6}{'accuracy':>10}{'macro-F1':>10}")
    for s, m in metrics.items():
        print(f"{s:<13}{m['n']:>6}{m['accuracy']:>10.3f}{m['macro_f1']:>10.3f}")
    for s in ("test", "ext_val" if "ext_val" in preds else "external_dev"):
        if s in preds:
            y, p = preds[s]
            present = sorted(set(y.tolist()))
            print(f"\nPer-class results on {s}:")
            print(classification_report(y, p, labels=present, target_names=[NAMES[k] for k in present],
                                        digits=3, zero_division=0))

    settings = {**settings, **sel}
    result = {"model": label, "settings": settings, "best_epoch": best["epoch"], "best_val_macro_f1": best["f1"],
              "train_seconds": sum(h["seconds"] for h in history), "history": history,
              "metrics": metrics, "classes": NAMES}
    if extra:
        result.update(extra)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2))
    plot_curves(history, best["epoch"], label, RESULTS / f"{name}_curves.png")
    plot_confusions(metrics, label, RESULTS / f"{name}_confusion.png")
    y, p = preds["test"]
    plot_errors(loaders["test"].dataset, y, p, f"{label}, test set", RESULTS / f"{name}_errors.png")
    ext = "ext_val" if "ext_val" in preds else "external_dev" if "external_dev" in preds else None
    if ext:
        y, p = preds[ext]
        plot_errors(loaders[ext].dataset, y, p,
                    f"{label}, {'new-source validation' if ext == 'ext_val' else 'own + web images (dev)'}",
                    RESULTS / f"{name}_errors_external.png")
    print(f"Saved results/{name}.json, figures and weights ({result['train_seconds'] / 60:.1f} min training)")
    return metrics
