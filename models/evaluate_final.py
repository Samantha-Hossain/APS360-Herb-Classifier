"""
evaluate_final.py  --  the ONE final evaluation of the frozen models on the sealed never-seen images.

Two modes:
  python models/evaluate_final.py            CHECK (default): loads every frozen model, evaluates it on the
                                             validation splits only and verifies that the numbers match the
                                             model's own results/<name>.json (weights loaded correctly, HOG
                                             refit identical). No sealed image is read.
  python models/evaluate_final.py --sealed   FINAL: runs the check first, then evaluates every model ONCE on
                                             the sealed sets. Refuses to run if results/final_eval_LOCK.txt
                                             exists (the lock is written BEFORE the first sealed image is
                                             read); --again overrides it and the rerun is logged in the lock.

Sealed / test sets (never used for training, model selection or tuning):
  test          Roboflow test split (already reported in the progress report; same source as training)
  own_final     sealed half of the first personal photos (65; dill photos are DRIED)
  web_final     sealed half of the web images (28)
  own2_test     new personal photos, every photo on the black table (143; a background never in training)
  never_seen    own_final + web_final + own2_test (236)  <- headline number
  never_seen_fresh  never_seen without the dried dill of own_final (secondary analysis, fixed 2026-12-03
                    BEFORE the sealed evaluation: all first-batch personal dill photos are dried, while all
                    training dill is fresh; web dill is kept because its state was not recorded)

Models (frozen; edit PRIMARY only if the tuning round selects a different two-branch configuration):
  each model is evaluated with its training data "Roboflow only" (progress report) and "multi-source"
  (final protocol); multi-source CNNs have 3 seeds -> mean +- std, plus a 3-seed ensemble (softmax average).
  HOG + SVM is refit with its stored C on its stored training splits (deterministic).

Outputs (results/): final_eval.json (all metrics), final_eval_predictions.csv (one row per image and model,
for the qualitative figures without re-running), final_eval_table.tex, final_eval_perclass.tex,
final_eval_confusion.png. Check mode writes final_eval_check.json only.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

import herbs_common as hc
import baseline_hog_svm as hs
from train_twobranch import TwoBranchCNN

# ------------------------------------------------------------------ frozen models
PRIMARY = ["twobranch_multicrop_final", "twobranch_multicrop_final_seed1", "twobranch_multicrop_final_pat40_seed2"]
RESNET = ["resnet18_final", "resnet18_final_seed1", "resnet18_final_seed2"]
ROWS = [   # (key, model, training data, kind, result names)
    ("hog_rf", "HOG + linear SVM", "Roboflow only", "hog", ["hog_svm"]),
    ("hog_ms", "HOG + linear SVM", "multi-source", "hog", ["hog_svm_final"]),
    ("res_rf", "ResNet-18 (fine-tuned)", "Roboflow only", "resnet", ["resnet18"]),
    ("res_ms", "ResNet-18 (fine-tuned)", "multi-source", "resnet", RESNET),
    ("two_rf", "Two-branch CNN", "Roboflow only", "twobranch", ["twobranch"]),
    ("two_ms", "Two-branch CNN", "multi-source", "twobranch", PRIMARY),
]
ENSEMBLES = [("res_ens", "res_ms"), ("two_ens", "two_ms")]   # softmax average over the seeds of a row

# ------------------------------------------------------------------ evaluation sets
DEV = {"val": ["val"], "own_dev": ["own_dev"], "web_dev": ["web_dev"], "own2_val": ["own2_val"],
       "ext_val": ["own2_val", "own_dev", "web_dev"]}
SEALED = {"test": ["test"], "own_final": ["own_final"], "web_final": ["web_final"], "own2_test": ["own2_test"],
          "never_seen": ["own_final", "web_final", "own2_test"],
          "never_seen_fresh": ["own_final", "web_final", "own2_test"]}
DRIED = ("own_final", hc.CLASSES.index("dill"))   # excluded from never_seen_fresh
TABLE_COLS = [("test", "Roboflow test"), ("own_final", "Old personal"), ("web_final", "Web"),
              ("own2_test", "New personal"), ("never_seen", "All never-seen"), ("never_seen_fresh", "Fresh only")]
LOCK = hc.RESULTS / "final_eval_LOCK.txt"


# ------------------------------------------------------------------ models
def load_cnn(name, kind):
    settings = json.loads((hc.RESULTS / f"{name}.json").read_text())["settings"]
    if kind == "resnet":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(hc.CLASSES))
    else:
        use = ("texture", "global") if settings.get("branch", "both") == "both" else (settings["branch"],)
        model = TwoBranchCNN(dropout=settings.get("dropout", 0.3), use=use,
                             texture_crops=settings.get("texture_crops") or "centre")   # old model: centre crop
    model.load_state_dict(torch.load(hc.RESULTS / f"{name}.pt", map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def cnn_probs(model, ds):
    out = [torch.softmax(model(x), 1) for x, _ in DataLoader(ds, batch_size=64)]
    return torch.cat(out).numpy() if out else np.zeros((0, len(hc.CLASSES)))


class HogModel:
    """Refit HOG + SVM with the stored C and training splits (LinearSVC is seeded -> identical model)."""
    cache = {}

    def __init__(self, name):
        s = json.loads((hc.RESULTS / f"{name}.json").read_text())["settings"]
        X, y = [], []
        for split in s.get("train_splits") or ["train"]:
            Xs, ys = self.features(split)
            X.append(Xs)
            y.append(ys)
        self.model = hs.make_model(s["C_chosen"]).fit(np.concatenate(X), np.concatenate(y))

    @classmethod
    def features(cls, split):
        if split not in cls.cache:
            paths, y = hs.load_split(hc.DATA, split)
            cls.cache[split] = (hs.hog_features(paths), y)
        return cls.cache[split]

    def probs(self, split):   # one-hot of the predicted class (no probabilities for an SVM)
        X, _ = self.features(split)
        return np.eye(len(hc.CLASSES))[self.model.predict(X)] if len(X) else np.zeros((0, len(hc.CLASSES)))


# ------------------------------------------------------------------ helpers
def combine(base, parts, drop_dried=False):
    """Concatenate base splits into one evaluation set: (labels, split of each image, index within split)."""
    ys, src, idx = [], [], []
    for s in parts:
        y = base[s]["labels"]
        keep = np.ones(len(y), bool)
        if drop_dried and s == DRIED[0]:
            keep = y != DRIED[1]
        ys.append(y[keep])
        src += [s] * int(keep.sum())
        idx += np.flatnonzero(keep).tolist()
    return np.concatenate(ys), src, idx


def set_probs(probs, src, idx):
    return np.stack([probs[s][i] for s, i in zip(src, idx)]) if src else np.zeros((0, len(hc.CLASSES)))


def mean_std(values):
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def evaluate(sets, base, available, rows):
    """probs[name][split] for every model, then metrics per evaluation set; returns (results, preds)."""
    splits = sorted({s for parts in sets.values() for s in parts})
    probs = {}
    for _, _, _, kind, names in rows:
        for name in names:
            if name not in available:
                continue
            t = time.time()
            if kind == "hog":
                m = HogModel(name)
                probs[name] = {s: m.probs(s) for s in splits}
            else:
                m = load_cnn(name, kind)
                probs[name] = {s: cnn_probs(m, base[s]["ds"]) for s in splits}
            print(f"  evaluated {name:40s} ({time.time() - t:.0f}s)", flush=True)
    for key, src_row in ENSEMBLES:
        names = [n for n in dict((r[0], r[4]) for r in rows)[src_row] if n in probs]
        if len(names) > 1:
            probs[key] = {s: np.mean([probs[n][s] for n in names], axis=0) for s in splits}

    results, preds = {}, {}
    for set_name, parts in sets.items():
        y, src, idx = combine(base, parts, drop_dried=set_name == "never_seen_fresh")
        preds[set_name] = {"y": y, "src": src, "idx": idx}
        for name, pr in probs.items():
            p = set_probs(pr, src, idx).argmax(1)
            results.setdefault(name, {})[set_name] = hc.split_metrics(y, p)
            preds[set_name][name] = set_probs(pr, src, idx)
    return results, preds


def summarise(results, rows):
    """Mean +- std over the seeds of each row (and the ensembles as single models)."""
    summary = {}
    entries = [(k, m, d, names) for k, m, d, _, names in rows] + \
              [(k, dict((r[0], r[1]) for r in rows)[src] + ", 3-seed ensemble", "multi-source", [k])
               for k, src in ENSEMBLES]
    for key, model, data, names in entries:
        names = [n for n in names if n in results]
        if not names:
            continue
        row = {"model": model, "training": data, "members": names, "sets": {}}
        for set_name in results[names[0]]:
            ms = [results[n][set_name] for n in names]
            f1m, f1s = mean_std([m["macro_f1"] for m in ms])
            accm, accs = mean_std([m["accuracy"] for m in ms])
            per_class = {c: float(np.mean([m["per_class"][c]["f1-score"] for m in ms])) for c in hc.NAMES}
            row["sets"][set_name] = {"n": ms[0]["n"], "macro_f1_mean": f1m, "macro_f1_std": f1s,
                                     "accuracy_mean": accm, "accuracy_std": accs, "per_class_f1_mean": per_class,
                                     "classes_present": ms[0]["classes_present"]}
        summary[key] = row
    return summary


def print_summary(summary, set_names):
    print(f"\n{'macro-F1 (mean +- std over seeds)':48s}" + "".join(f"{s[:16]:>18s}" for s in set_names))
    for key, row in summary.items():
        label = f"{row['model']} [{row['training']}, {len(row['members'])}x]"
        cells = []
        for s in set_names:
            v = row["sets"].get(s)
            cells.append(f"{v['macro_f1_mean']:.3f}" + (f" +-{v['macro_f1_std']:.3f}" if v and v["macro_f1_std"] else "")
                         if v else "-")
        print(f"{label[:48]:48s}" + "".join(f"{c:>18s}" for c in cells))


# ------------------------------------------------------------------ outputs (sealed mode)
def fmt(v):
    s = f"{v['macro_f1_mean']:.2f}"
    return s + (f"\\,$\\pm$\\,{v['macro_f1_std']:.2f}" if v["macro_f1_std"] else "")


def write_tables(summary, sets_n):
    head = " & ".join(f"{lab} ({sets_n[s]})" for s, lab in TABLE_COLS)
    lines = ["\\begin{tabular}{ll" + "c" * len(TABLE_COLS) + "}", "\\toprule",
             f"Model & Training & {head} \\\\", "\\midrule"]
    for key, row in summary.items():
        lines.append(f"{row['model']} & {row['training']} & " +
                     " & ".join(fmt(row["sets"][s]) for s, _ in TABLE_COLS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (hc.RESULTS / "final_eval_table.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{ll" + "c" * len(hc.NAMES) + "c}", "\\toprule",
             "Model & Training & " + " & ".join(hc.NAMES) + " & Macro \\\\", "\\midrule"]
    for key, row in summary.items():
        v = row["sets"]["never_seen"]
        lines.append(f"{row['model']} & {row['training']} & " +
                     " & ".join(f"{v['per_class_f1_mean'][c]:.2f}" for c in hc.NAMES) +
                     f" & {v['macro_f1_mean']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (hc.RESULTS / "final_eval_perclass.tex").write_text("\n".join(lines) + "\n")


def write_predictions(preds, base, names):
    with open(hc.RESULTS / "final_eval_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "split", "file", "true"] + [f"{n}_{c}" for n in names for c in ("pred", "conf")])
        for set_name in ("test", "never_seen"):
            P = preds[set_name]
            for k, (y, s, i) in enumerate(zip(P["y"], P["src"], P["idx"])):
                path = Path(base[s]["ds"].paths[i]).relative_to(hc.DATA).as_posix()
                row = [set_name, s, path, hc.CLASSES[y]]
                for n in names:
                    pr = P[n][k]
                    row += [hc.CLASSES[int(pr.argmax())], f"{pr.max():.3f}"]
                w.writerow(row)


def plot_confusions(results, keys_labels):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(keys_labels), figsize=(4.3 * len(keys_labels), 4.1))
    for ax, (key, label) in zip(np.atleast_1d(axes), keys_labels):
        m = results[key]["never_seen"]
        cm = np.array(m["confusion_matrix"])
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
        for i in range(len(hc.CLASSES)):
            for j in range(len(hc.CLASSES)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(hc.CLASSES)), hc.NAMES, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(hc.CLASSES)), hc.NAMES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{label}\nmacro-F1 {m['macro_f1']:.2f}, acc {m['accuracy']:.2f}", fontsize=9)
    plt.tight_layout()
    fig.savefig(hc.RESULTS / "final_eval_confusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed", action="store_true", help="the one final evaluation on the sealed sets")
    ap.add_argument("--again", action="store_true", help="rerun the sealed evaluation (logged in the lock file)")
    ap.add_argument("--threads", type=int, default=0, help="limit CPU threads (e.g. while training runs)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    hc.RESULTS.mkdir(exist_ok=True)

    names = [n for *_, ns in ROWS for n in ns]
    available = [n for n in names if (hc.RESULTS / f"{n}.json").exists()
                 and (hc.RESULTS / f"{n}.pt").exists() == (n not in ("hog_svm", "hog_svm_final"))]
    missing = [n for n in names if n not in available]
    if missing:
        print("Missing frozen models: " + ", ".join(missing))
        if args.sealed:
            raise SystemExit("All frozen models must exist before the sealed evaluation.")

    # ---------- 1. check on validation splits (no sealed image read) ----------
    print("CHECK: evaluating every model on the validation splits ...")
    base = {s: {"ds": hc.HerbImages(s)} for s in sorted({p for ps in DEV.values() for p in ps})}
    for s in base:
        base[s]["labels"] = np.asarray(base[s]["ds"].labels)
    res_dev, _ = evaluate(DEV, base, available, ROWS)
    problems = []
    for n in available:
        stored = json.loads((hc.RESULTS / f"{n}.json").read_text())["metrics"]
        for s in ("val", "own_dev", "web_dev", "own2_val", "ext_val"):
            if s in stored and abs(stored[s]["macro_f1"] - res_dev[n][s]["macro_f1"]) > 1e-3:
                problems.append(f"{n} {s}: stored {stored[s]['macro_f1']:.4f} vs now {res_dev[n][s]['macro_f1']:.4f}")
    summary_dev = summarise(res_dev, ROWS)
    print_summary(summary_dev, list(DEV))
    (hc.RESULTS / "final_eval_check.json").write_text(json.dumps(
        {"models": available, "missing": missing, "problems": problems, "summary": summary_dev}, indent=2))
    if problems:
        print("\nCHECK FAILED (reproduced validation numbers differ from the stored results):")
        print("\n".join("  " + p for p in problems))
        raise SystemExit(1)
    print(f"\nCHECK PASSED: {len(available)} models reproduce their stored validation results.")
    if not args.sealed:
        print("No sealed image was read. Run with --sealed for the one final evaluation.")
        return

    # ---------- 2. the one sealed evaluation ----------
    if LOCK.exists() and not args.again:
        raise SystemExit(f"{LOCK.name} exists: the sealed evaluation has already been run. Use the saved results "
                         "(or --again, which is logged).")
    rerun = LOCK.exists()
    with open(LOCK, "a") as fh:   # written BEFORE the first sealed image is read
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  sealed evaluation {'RERUN ' if rerun else ''}"
                 f"started; models: {', '.join(available)}\n")
    print("\nSEALED: evaluating every model once on the sealed sets ...")
    sealed_splits = sorted({p for ps in SEALED.values() for p in ps})
    base = {s: {"ds": hc.HerbImages(s, allow_sealed=True)} for s in sealed_splits}
    for s in base:
        base[s]["labels"] = np.asarray(base[s]["ds"].labels)
    results, preds = evaluate(SEALED, base, available, ROWS)
    summary = summarise(results, ROWS)
    print_summary(summary, list(SEALED))

    sets_n = {s: len(preds[s]["y"]) for s in SEALED}
    (hc.RESULTS / "final_eval.json").write_text(json.dumps(
        {"date": time.strftime("%Y-%m-%d %H:%M"), "sets": {s: {"parts": p, "n": sets_n[s]} for s, p in SEALED.items()},
         "dried_excluded_from_never_seen_fresh": f"{DRIED[0]}/dill", "summary": summary, "per_model": results},
        indent=2))
    write_tables(summary, sets_n)
    write_predictions(preds, base, [n for n in results])
    plot_confusions(results, [("hog_svm_final", "HOG + SVM (multi-source)"),
                              ("res_ens", "ResNet-18 (3-seed ensemble)"),
                              ("two_ens", "Two-branch CNN (3-seed ensemble)")])
    with open(LOCK, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  finished\n")
    print("\nSaved results/final_eval.json, final_eval_predictions.csv, final_eval_table.tex, "
          "final_eval_perclass.tex, final_eval_confusion.png")


if __name__ == "__main__":
    main()
