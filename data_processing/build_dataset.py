"""
build_dataset.py  --  turns the per-herb folders in Dataset/clean/ (plus your own photos)
into the final train / val / test sets.

Steps (all seeded, so the result is reproducible):
  1. Remove Roboflow's augmented copies (same file name before ".rf.", different hash).
  2. Remove near-duplicate images using a perceptual hash (also catches the overlap
     between the two bay-leaf datasets and video frames). Images that are near-identical
     but carry DIFFERENT class labels are removed entirely (label conflict).
  3. Randomly cap every class at CAP images.
  4. Split each class 70/15/15 into train/val/test. Visually similar images (small
     perceptual-hash distance) are kept together in ONE split to prevent leakage.
  5. Resize everything to SIZE x SIZE (shorter side to SIZE, then centre crop) and save
     as JPEG into Dataset/processed/.
  6. External test images: own photos (Dataset/own_photos/<class>/) and web images
     (Dataset/web_test/<class>/) are processed the same way. Any of them that matches a Roboflow
     image (Hamming <= LEAK_DIST) or duplicates another is removed. Each set is split 50/50 into
     *_dev (use now) and *_final (SEALED until the final report).
  7. Write counts (csv + LaTeX table), a manifest of every file, a report of everything
     removed, and a sample grid figure.

Usage (from the Project folder):
    python data_processing/build_dataset.py
Needs only: pillow, numpy, matplotlib   (pillow-heif is optional, for iPhone .heic photos)
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:  # optional: lets Pillow open iPhone .heic photos
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# ----------------------------- settings -----------------------------
CLASSES = ["basil", "bay_leaf", "dill", "rosemary", "green_onion"]
SEED = 42
CAP = 600                    # max images per class after de-duplication
SIZE = 256                   # processed image size (SIZE x SIZE)
DROP_DIST = 2                # Hamming distance (of 64 bits) <= this  -> treated as the same image
GROUP_DIST = 10              # Hamming distance <= this -> kept together in one split
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
OWN_SPLIT = {"own_dev": 0.5, "own_final": 0.5}
WEB_SPLIT = {"web_dev": 0.5, "web_final": 0.5}
LEAK_DIST = 4                # own/web image within this Hamming distance of ANY Roboflow image -> removed
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
# --------------------------------------------------------------------


def list_images(folder):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)


def load_rgb(path):
    im = Image.open(path)
    if im.format == "JPEG":
        try:
            im.draft("RGB", (1024, 1024))  # fast decode for big phone photos
        except Exception:
            pass
    im = ImageOps.exif_transpose(im)       # respect phone rotation
    return im.convert("RGB")


# ---- perceptual hash (64 bit, pHash) implemented with numpy only ----
def _dct_matrix(n=32):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return (m * np.sqrt(2 / n)).astype(np.float64)


_DCT = _dct_matrix(32)


def phash_bits(im):
    g = im.convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float64)
    low = (_DCT @ a @ _DCT.T)[:8, :8]
    return (low > np.median(low)).astype(np.uint8).flatten()


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def close_pairs(bits, max_dist, chunk=500):
    """All index pairs (i<j) whose Hamming distance <= max_dist, with their distance."""
    A = bits.astype(np.float32)
    B = 1.0 - A
    n = len(A)
    out = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ham = 64 - (A[s:e] @ A.T + B[s:e] @ B.T)
        ii, jj = np.nonzero(ham <= max_dist + 0.5)
        for i, j in zip(ii + s, jj):
            if i < j:
                out.append((int(i), int(j), int(round(ham[i - s, j]))))
    return out


def split_groups(groups, fractions, rng):
    """groups: list of lists of items. Returns {split_name: [items]} with sizes close to the
    fractions, never splitting a group."""
    groups = sorted(groups, key=lambda g: (-len(g), rng.random()))
    total = sum(len(g) for g in groups)
    target = {k: v * total for k, v in fractions.items()}
    got = {k: 0 for k in fractions}
    out = {k: [] for k in fractions}
    for g in groups:
        k = max(fractions, key=lambda s: target[s] - got[s])
        out[k].extend(g)
        got[k] += len(g)
    return out


def groups_by_similarity(items, bits_of, same_class=True, labels=None):
    """Cluster items whose hashes are within GROUP_DIST. Returns list of lists."""
    n = len(items)
    if n == 0:
        return []
    bits = np.stack([bits_of[x] for x in items])
    uf = UnionFind(n)
    for i, j, d in close_pairs(bits, GROUP_DIST):
        if not same_class or labels[i] == labels[j]:
            uf.union(i, j)
    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(items[i])
    return list(clusters.values())


def process_and_save(src, dst):
    im = load_rgb(src)
    w, h = im.size
    s = SIZE / min(w, h)
    im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.LANCZOS)
    w, h = im.size
    l, t = (w - SIZE) // 2, (h - SIZE) // 2
    im = im.crop((l, t, l + SIZE, t + SIZE))
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "JPEG", quality=95)


def _rmtree_retry(path, tries=10):
    """shutil.rmtree that survives OneDrive / Explorer briefly locking a folder
    (WinError 5 'Access is denied' right after its files were deleted)."""
    import os, stat, time

    def _onerror(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass  # retried by the outer loop

    for k in range(tries):
        shutil.rmtree(path, onerror=_onerror)
        if not path.exists():
            return
        time.sleep(1 + k)
    raise SystemExit(f"Could not delete {path}. Close any Explorer window / image viewer showing it, "
                     f"or pause OneDrive syncing, then rerun.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()
    project = Path(args.project)
    clean, own, out = project / "Dataset" / "clean", project / "Dataset" / "own_photos", project / "Dataset" / "processed"
    web = project / "Dataset" / "web_test"
    rng = random.Random(SEED)

    missing = [c for c in CLASSES if not (clean / c).is_dir()]
    if missing:
        have = sorted(p.name for p in clean.iterdir()) if clean.is_dir() else "(no Dataset/clean folder)"
        raise SystemExit(f"Missing folders in {clean}: {missing}\nFound: {have}")

    if out.exists():
        _rmtree_retry(out)  # processed/ is generated output only
    out.mkdir(parents=True, exist_ok=True)

    report = []
    stats = {c: defaultdict(int) for c in CLASSES}

    # ---------- 1. collect + Roboflow augmented copies ----------
    kept_paths, bad = [], []
    for c in CLASSES:
        files = list_images(clean / c)
        stats[c]["cleaned"] = len(files)
        seen = {}
        for f in files:
            stem = f.name.split(".rf.")[0]
            if stem in seen:
                stats[c]["roboflow_copies"] += 1
                report.append(f"[roboflow copy] {c}: {f.name}  (kept {seen[stem].name})")
            else:
                seen[stem] = f
        kept_paths += [(c, f) for f in seen.values()]

    # ---------- 2. perceptual hashes + near-duplicates ----------
    items, labels, bits_of = [], [], {}
    for c, f in kept_paths:
        try:
            with load_rgb(f) as im:
                bits_of[f] = phash_bits(im)
                items.append(f)
                labels.append(c)
                stats[c]["_px_" + str(f)] = im.size[0] * im.size[1]
        except Exception as e:
            bad.append(f"[unreadable] {f}: {e}")
    report += bad
    print(f"Hashed {len(items)} images.")

    bits = np.stack([bits_of[f] for f in items])
    uf = UnionFind(len(items))
    for i, j, d in close_pairs(bits, DROP_DIST):
        uf.union(i, j)
    clusters = defaultdict(list)
    for i in range(len(items)):
        clusters[uf.find(i)].append(i)

    survivors = []
    for idxs in clusters.values():
        classes_here = {labels[i] for i in idxs}
        if len(classes_here) > 1:
            for i in idxs:
                stats[labels[i]]["label_conflict"] += 1
            report.append("[label conflict -> all removed] " + ", ".join(f"{labels[i]}:{items[i].name}" for i in idxs))
            continue
        keep = max(idxs, key=lambda i: stats[labels[i]]["_px_" + str(items[i])])
        survivors.append(keep)
        for i in idxs:
            if i != keep:
                stats[labels[i]]["near_duplicates"] += 1
                report.append(f"[near duplicate] {labels[i]}: {items[i].name}  (kept {items[keep].name})")

    by_class = defaultdict(list)
    for i in survivors:
        by_class[labels[i]].append(items[i])
    for c in CLASSES:
        by_class[c].sort()
        stats[c]["after_dedup"] = len(by_class[c])

    # ---------- 3. cap ----------
    for c in CLASSES:
        if len(by_class[c]) > CAP:
            by_class[c] = sorted(rng.sample(by_class[c], CAP))
        stats[c]["used"] = len(by_class[c])

    # ---------- 4. group-aware stratified split ----------
    manifest = []
    split_files = {c: {} for c in CLASSES}
    for c in CLASSES:
        groups = groups_by_similarity(by_class[c], bits_of, same_class=False)
        stats[c]["largest_group"] = max((len(g) for g in groups), default=0)
        split_files[c] = split_groups(groups, SPLIT, rng)
        for sp, fl in split_files[c].items():
            stats[c][sp] = len(fl)
            for f in sorted(fl):
                dst = out / sp / c / (f.stem + ".jpg")
                process_and_save(f, dst)
                manifest.append((str(dst.relative_to(out)), c, sp, str(f.relative_to(project))))

    # ---------- 5. external test images: own photos + web images ----------
    # Each is checked against EVERY Roboflow image (also ones dropped by the cap): a match means the
    # image is not really "never seen" (e.g. a web picture that Roboflow also scraped) -> removed.
    source_bits = np.stack([bits_of[f] for f in items])
    for tag, folder, split_fracs in [("own", own, OWN_SPLIT), ("web", web, WEB_SPLIT)]:
        total = 0
        for c in CLASSES:
            d = folder / c
            files = list_images(d) if d.is_dir() else []
            hashes, keep = {}, []
            for f in files:
                try:
                    with load_rgb(f) as im:
                        h = phash_bits(im)
                except Exception as e:
                    report.append(f"[unreadable] {f}: {e}")
                    continue
                d_src = int((source_bits != h).sum(1).min())
                if d_src <= LEAK_DIST:
                    stats[c][f"{tag}_removed"] += 1
                    report.append(f"[{tag} image matches a Roboflow image (Hamming {d_src}) -> removed] {c}: {f.name}")
                    continue
                dup = next((g for g in keep if int((hashes[g] != h).sum()) <= DROP_DIST), None)
                if dup is not None:
                    stats[c][f"{tag}_removed"] += 1
                    report.append(f"[{tag} duplicate -> removed] {c}: {f.name}  (kept {dup.name})")
                    continue
                hashes[f] = h
                keep.append(f)
            if not keep:
                continue
            groups = groups_by_similarity(keep, hashes, same_class=False)
            parts = split_groups(groups, split_fracs, rng)
            for sp, fl in parts.items():
                stats[c][sp] = len(fl)
                for k, f in enumerate(sorted(fl)):
                    dst = out / sp / c / f"{c}_{k:03d}.jpg"
                    process_and_save(f, dst)
                    manifest.append((str(dst.relative_to(out)), c, sp, str(f.relative_to(project))))
            total += len(keep)
        if total == 0:
            print(f"NOTE: no {tag} images found in {folder} (expected {folder}/<class>/*.jpg)")

    # ---------- 6. outputs ----------
    cols = ["cleaned", "roboflow_copies", "near_duplicates", "label_conflict", "after_dedup", "used",
            "train", "val", "test", "own_removed", "own_dev", "own_final", "web_removed", "web_dev", "web_final"]
    with open(out / "counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class"] + cols)
        for c in CLASSES:
            w.writerow([c] + [stats[c][k] for k in cols])
        w.writerow(["total"] + [sum(stats[c][k] for c in CLASSES) for k in cols])
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "split", "source_file"])
        w.writerows(manifest)
    (out / "removed_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    name = {"basil": "Basil", "bay_leaf": "Bay leaf", "dill": "Dill", "rosemary": "Rosemary", "green_onion": "Green onion"}
    tcols = ["cleaned", "used", "train", "val", "test", "own_dev", "own_final", "web_dev", "web_final"]
    tex = ["\\begin{tabular}{l" + "r" * len(tcols) + "}", "\\toprule",
           " & & & \\multicolumn{3}{c}{Roboflow split} & \\multicolumn{2}{c}{Personal photos} & \\multicolumn{2}{c}{Web images} \\\\",
           "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
           "Class & Raw & Used & Train & Val & Test & Dev & Final & Dev & Final \\\\", "\\midrule"]
    for c in CLASSES:
        tex.append(f"{name[c]} & " + " & ".join(str(stats[c][k]) for k in tcols) + " \\\\")
    tot = lambda k: sum(stats[c][k] for c in CLASSES)
    tex += ["\\midrule", "Total & " + " & ".join(str(tot(k)) for k in tcols) + " \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (out / "counts_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # sample grid: 6 training images per class
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(9, 7.5))
    for r, c in enumerate(CLASSES):
        files = sorted((out / "train" / c).glob("*.jpg"))
        pick = rng.sample(files, min(6, len(files)))
        for k in range(6):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(pick):
                ax.imshow(Image.open(pick[k]))
            if k == 0:
                ax.text(-0.05, 0.5, name[c], transform=ax.transAxes, ha="right", va="center", fontsize=11)
    plt.tight_layout()
    fig.savefig(out / "sample_grid.png", dpi=150, bbox_inches="tight")

    print("\nclass          cleaned  rf-copies  near-dup  conflict  used  train  val  test  own_dev  own_final"
          "  web_dev  web_final  web_removed  biggest-group")
    for c in CLASSES:
        s = stats[c]
        print(f"{c:<14}{s['cleaned']:>7}{s['roboflow_copies']:>11}{s['near_duplicates']:>10}{s['label_conflict']:>10}"
              f"{s['used']:>6}{s['train']:>7}{s['val']:>5}{s['test']:>6}{s['own_dev']:>9}{s['own_final']:>11}"
              f"{s['web_dev']:>9}{s['web_final']:>11}{s['web_removed']:>13}{s['largest_group']:>15}")
    print(f"\nWrote everything to {out}")
    print("own_final and web_final are sealed: do not evaluate on them until the final report.")


if __name__ == "__main__":
    main()
