"""
build_dataset.py  --  turns the per-herb folders in Dataset/clean/ (plus personal and web photos)
into the final train / val / test sets in Dataset/processed/.

TWO MODES
  Default (frozen): Dataset/progress_report_build/ holds a byte-exact copy of the progress-report
      build (2,100 images: Roboflow train/val/test + personal/web dev/final halves, with manifest,
      counts, removal report and checksums). It is restored unchanged and only the NEW photos
      (step 7) are added on top. This keeps the old splits and the sealed halves identical no matter
      which Pillow/numpy version runs the script (the random split depends on the perceptual hashes,
      which change slightly between library versions: the frozen build was made with Pillow 10.2.0 /
      numpy 1.26.4; Pillow 12.3 reshuffles 171 of the 188 personal/web images).
  --from-scratch: the original pipeline (steps 1-6 below). Kept as the record of how the frozen build
      was made; with other library versions it produces a different split and then stops at the
      sealed check (step 6) without touching processed/.

Steps (all seeded, so the result is reproducible with the same library versions):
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
     The own/web assignment is checked against Dataset/sealed_external.csv. Any difference -> stop
     BEFORE processed/ is touched. Never add photos to own_photos/ or web_test/: use step 7.
  7. New multi-source photos (final report), split by PHOTO SESSION, not at random:
         Dataset/own_photos_2/<class>/*.jpg + sessions.csv     -> own2_train, own2_val, own2_test
             (sessions.csv is written by split_new_photos.py from the capture times)
         or  Dataset/<source>/{train,val,test}/<class>/*.jpg   (split by hand)
         Dataset/family_photos/test/<class>/*.jpg              -> family_test (test only)
     Checks: removed if within LEAK_DIST of any Roboflow / own / web image or a duplicate
     (DROP_DIST) of an earlier new photo; a val/test photo within GROUP_DIST of a train photo
     of the same source is removed (same rule that keeps similar Roboflow images in one split).
  8. Write counts (csv + LaTeX table), a manifest of every file, a report of everything
     removed, and a sample grid figure.

Usage (from the Project folder):
    python data_processing/build_dataset.py               # frozen build + new photos
    python data_processing/build_dataset.py --check-only  # run every check, print counts, write nothing
Needs only: pillow, numpy, matplotlib   (pillow-heif is optional, for iPhone .heic photos)
"""
import argparse
import csv
import hashlib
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
FROZEN_DIR = "progress_report_build"   # in Dataset/: byte-exact copy of the progress-report build
SEALED_FILE = "sealed_external.csv"    # in Dataset/: frozen own/web dev+final assignment
OLD_SPLITS = ["train", "val", "test", "own_dev", "own_final", "web_dev", "web_final"]
NEW_SOURCES = [("own2", "own_photos_2"), ("family", "family_photos")]   # (tag, folder in Dataset/)
NEW_SPLITS = ("train", "val", "test")  # session folders inside each new source
OLD_COLS = ["cleaned", "roboflow_copies", "near_duplicates", "label_conflict", "after_dedup", "used",
            "train", "val", "test", "own_removed", "own_dev", "own_final", "web_removed", "web_dev", "web_final"]
NAME = {"basil": "Basil", "bay_leaf": "Bay leaf", "dill": "Dill", "rosemary": "Rosemary", "green_onion": "Green onion"}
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


def hash_files(files, report):
    """{path: 64-bit hash} for every readable file."""
    out = {}
    for f in files:
        try:
            with load_rgb(f) as im:
                out[f] = phash_bits(im)
        except Exception as e:
            report.append(f"[unreadable] {f}: {e}")
    return out


# --------------------------- old splits: from scratch ---------------------------
def split_from_scratch(project, stats, report, jobs):
    """Steps 1-6 (the original pipeline). Appends to jobs; returns (hashes that new photos must not
    match, rng)."""
    clean, own = project / "Dataset" / "clean", project / "Dataset" / "own_photos"
    web = project / "Dataset" / "web_test"
    rng = random.Random(SEED)

    # ---------- 1. collect + Roboflow augmented copies ----------
    kept_paths = []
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
            report.append(f"[unreadable] {f}: {e}")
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
    for c in CLASSES:
        groups = groups_by_similarity(by_class[c], bits_of, same_class=False)
        stats[c]["largest_group"] = max((len(g) for g in groups), default=0)
        for sp, fl in split_groups(groups, SPLIT, rng).items():
            stats[c][sp] = len(fl)
            for f in sorted(fl):
                jobs.append((f, Path(sp) / c / (f.stem + ".jpg"), c, sp))

    # ---------- 5. external test images: own photos + web images ----------
    # Each is checked against EVERY Roboflow image (also ones dropped by the cap): a match means the
    # image is not really "never seen" (e.g. a web picture that Roboflow also scraped) -> removed.
    source_bits = np.stack([bits_of[f] for f in items])
    external_bits = []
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
            external_bits += [hashes[f] for f in keep]
            groups = groups_by_similarity(keep, hashes, same_class=False)
            for sp, fl in split_groups(groups, split_fracs, rng).items():
                stats[c][sp] = len(fl)
                for k, f in enumerate(sorted(fl)):
                    jobs.append((f, Path(sp) / c / f"{c}_{k:03d}.jpg", c, sp))
            total += len(keep)
        if total == 0:
            print(f"NOTE: no {tag} images found in {folder} (expected {folder}/<class>/*.jpg)")
    return np.concatenate([source_bits] + ([np.stack(external_bits)] if external_bits else [])), rng


# --------------------------- old splits: frozen copy ---------------------------
def load_frozen(project, frozen, stats, report):
    """Reads the frozen progress-report build. Returns (manifest rows, hashes that new photos must not
    match). The images themselves are copied byte-for-byte when processed/ is written."""
    # every frozen image must still match its checksum
    bad = []
    for line in (frozen / "checksums.md5").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        p = frozen / rel.lstrip("*").lstrip("./")
        if not p.is_file() or hashlib.md5(p.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    if bad:
        raise SystemExit(f"{len(bad)} frozen images in {frozen} are missing or changed, e.g. {bad[:3]}. "
                         "Restore the folder (OneDrive version history) before building.")
    with open(frozen / "manifest.csv", newline="") as fh:
        rows = [tuple(r) for r in list(csv.reader(fh))[1:]]
    with open(frozen / "counts.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["class"] in stats:
                for k in OLD_COLS:
                    stats[r["class"]][k] = int(r[k])
    report += (frozen / "removed_report.txt").read_text(encoding="utf-8").splitlines()

    # hashes of every Roboflow image (also ones not used) + every personal/web image, cached
    files = [p for c in CLASSES for p in list_images(project / "Dataset" / "clean" / c)]
    files += [p for d in ("own_photos", "web_test") for c in CLASSES
              for p in (list_images(project / "Dataset" / d / c) if (project / "Dataset" / d / c).is_dir() else [])]
    rel = [str(p.relative_to(project)) for p in files]
    cache = frozen / "hashes.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["paths"]) == rel:
            return rows, z["bits"]
    print(f"Hashing {len(files)} Roboflow/personal/web images once for the leak check (cached afterwards)...")
    h = hash_files(files, report)
    bits = np.stack([h[f] for f in files if f in h])
    np.savez(cache, paths=np.array([r for f, r in zip(files, rel) if f in h]), bits=bits)
    return rows, bits


# ------------------------------- new photos -------------------------------
def add_new_photos(project, blocked, stats, report, jobs):
    """Step 7. Returns the list of new count columns."""
    new_cols = []
    for tag, folder_name in NEW_SOURCES:
        folder = project / "Dataset" / folder_name
        if not folder.is_dir():
            continue
        sessions_csv = folder / "sessions.csv"
        if sessions_csv.exists():   # layout <class>/*.jpg, split written by split_new_photos.py
            with open(sessions_csv, newline="") as fh:
                rows = list(csv.DictReader(fh))
            listed = {r["file"] for r in rows}
            unlisted = [p.relative_to(folder).as_posix() for c in CLASSES if (folder / c).is_dir()
                        for p in list_images(folder / c) if p.relative_to(folder).as_posix() not in listed]
            if unlisted:
                raise SystemExit(f"{len(unlisted)} photos in {folder} are not in sessions.csv yet (e.g. {unlisted[:3]}). "
                                 "Run: python data_processing/split_new_photos.py")
            files_for = lambda sp, c, rows=rows, folder=folder: [
                folder / r["file"] for r in rows if r["split"] == sp and r["class"] == c and (folder / r["file"]).exists()]
        else:                       # layout {train,val,test}/<class>/*.jpg
            odd = [p.name for p in folder.iterdir() if p.is_dir() and p.name not in NEW_SPLITS]
            if odd:
                raise SystemExit(f"{folder} has folders {odd} but no sessions.csv. For <class>/ folders run "
                                 "python data_processing/split_new_photos.py first; otherwise use "
                                 f"{NEW_SPLITS} session folders with <class>/ inside.")
            files_for = lambda sp, c, folder=folder: (list_images(folder / sp / c)
                                                      if (folder / sp / c).is_dir() else [])
        new_cols.append(f"{tag}_removed")
        train_bits, kept_bits = [], []
        # order train -> val -> test, so a duplicate is always dropped from val/test, never from train
        for sp in NEW_SPLITS:
            name_sp = f"{tag}_{sp}"
            new_cols.append(name_sp)
            for c in CLASSES:
                keep = []
                for f, h in hash_files(files_for(sp, c), report).items():
                    where = f"{folder_name}/{f.relative_to(folder).as_posix()} ({sp})"
                    d_old = int((blocked != h).sum(1).min())
                    if d_old <= LEAK_DIST:
                        stats[c][f"{tag}_removed"] += 1
                        report.append(f"[{tag} photo matches a Roboflow/personal/web image (Hamming {d_old}) -> removed] {where}")
                        continue
                    if kept_bits and int((np.stack(kept_bits) != h).sum(1).min()) <= DROP_DIST:
                        stats[c][f"{tag}_removed"] += 1
                        report.append(f"[{tag} duplicate of an earlier {tag} photo -> removed] {where}")
                        continue
                    if sp != "train" and train_bits:
                        d_tr = int((np.stack(train_bits) != h).sum(1).min())
                        if d_tr <= GROUP_DIST:
                            stats[c][f"{tag}_removed"] += 1
                            report.append(f"[{tag} {sp} photo too similar to a {tag} train photo "
                                          f"(Hamming {d_tr}) -> removed] {where}")
                            continue
                    if sp == "train":
                        train_bits.append(h)
                    kept_bits.append(h)
                    keep.append(f)
                stats[c][name_sp] = len(keep)
                for k, f in enumerate(keep):
                    jobs.append((f, Path(name_sp) / c / f"{c}_{k:03d}.jpg", c, name_sp))
            missing_c = [c for c in CLASSES if stats[c][name_sp] == 0]
            if 0 < len(missing_c) < len(CLASSES):
                print(f"NOTE: {name_sp} has no images for {missing_c}")
    return new_cols


def write_counts(out, stats, new_cols):
    cols = OLD_COLS + new_cols
    with open(out / "counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class"] + cols)
        for c in CLASSES:
            w.writerow([c] + [stats[c][k] for k in cols])
        w.writerow(["total"] + [sum(stats[c][k] for c in CLASSES) for k in cols])

    tcols = ["cleaned", "used", "train", "val", "test", "own_dev", "own_final", "web_dev", "web_final"]
    # new photos: one column per session split, summed over all new sources
    new_by_split = {sp: [f"{tag}_{sp}" for tag, _ in NEW_SOURCES if f"{tag}_{sp}" in new_cols] for sp in NEW_SPLITS}
    has_new = any(new_by_split.values())
    for c in CLASSES:
        for sp in NEW_SPLITS:
            stats[c][f"new_{sp}"] = sum(stats[c][k] for k in new_by_split[sp])
    if has_new:
        tcols += [f"new_{sp}" for sp in NEW_SPLITS]
    head1 = " & & & \\multicolumn{3}{c}{Roboflow split} & \\multicolumn{2}{c}{Personal photos} & \\multicolumn{2}{c}{Web images}"
    rules = "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}"
    head2 = "Class & Raw & Used & Train & Val & Test & Dev & Final & Dev & Final"
    if has_new:
        head1 += " & \\multicolumn{3}{c}{New photos}"
        rules += "\\cmidrule(lr){11-13}"
        head2 += " & Train & Val & Test"
    tex = ["\\begin{tabular}{l" + "r" * len(tcols) + "}", "\\toprule", head1 + " \\\\", rules, head2 + " \\\\", "\\midrule"]
    for c in CLASSES:
        tex.append(f"{NAME[c]} & " + " & ".join(str(stats[c][k]) for k in tcols) + " \\\\")
    tot = lambda k: sum(stats[c][k] for c in CLASSES)
    tex += ["\\midrule", "Total & " + " & ".join(str(tot(k)) for k in tcols) + " \\\\",
            "\\bottomrule", "\\end{tabular}"]
    (out / "counts_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def sample_grid(out, rng):
    """6 random training images per class (from scratch mode only; the frozen grid is copied)."""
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
                ax.text(-0.05, 0.5, NAME[c], transform=ax.transAxes, ha="right", va="center", fontsize=11)
    plt.tight_layout()
    fig.savefig(out / "sample_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--from-scratch", action="store_true",
                    help="recompute the old splits instead of restoring the frozen progress-report build")
    ap.add_argument("--check-only", action="store_true", help="run every check and print counts; write nothing")
    args = ap.parse_args()
    project = Path(args.project)
    clean, out = project / "Dataset" / "clean", project / "Dataset" / "processed"
    frozen = project / "Dataset" / FROZEN_DIR

    missing = [c for c in CLASSES if not (clean / c).is_dir()]
    if missing:
        have = sorted(p.name for p in clean.iterdir()) if clean.is_dir() else "(no Dataset/clean folder)"
        raise SystemExit(f"Missing folders in {clean}: {missing}\nFound: {have}")

    # Nothing is written until every split has been decided and the sealed sets verified.
    # jobs = (source file, output path relative to processed/, class, split)
    jobs, report = [], []
    stats = {c: defaultdict(int) for c in CLASSES}
    row = lambda f, rel, c, sp: (str(rel), c, sp, str(f.relative_to(project)))
    use_frozen = frozen.is_dir() and not args.from_scratch
    if use_frozen:
        print(f"Restoring the frozen progress-report build from {frozen} (checksums verified).")
        old_rows, blocked = load_frozen(project, frozen, stats, report)
        rng = None
    else:
        blocked, rng = split_from_scratch(project, stats, report, jobs)
        old_rows = [row(*j) for j in jobs]

    # ---------- 6. the personal/web dev + final halves must not change ----------
    ext_rows = {r for r in old_rows if r[2] in OWN_SPLIT or r[2] in WEB_SPLIT}
    sealed_path = project / "Dataset" / SEALED_FILE
    if sealed_path.exists():
        with open(sealed_path, newline="") as fh:
            sealed = {tuple(r) for r in list(csv.reader(fh))[1:]}
        if ext_rows != sealed:
            lost, extra = sorted(sealed - ext_rows), sorted(ext_rows - sealed)
            msg = "\n".join([f"  missing now: {r}" for r in lost[:5]] + [f"  new/moved:   {r}" for r in extra[:5]])
            raise SystemExit(
                f"STOPPED: the personal/web dev+final halves differ from {sealed_path.name} "
                f"({len(lost)} missing, {len(extra)} new or moved).\n{msg}\n"
                "Dataset/processed/ was NOT touched. Run without --from-scratch, and put new photos in "
                "Dataset/own_photos_2/ (never in own_photos/ or web_test/).")
        print(f"Sealed check passed: personal/web dev+final halves identical to {sealed_path.name} ({len(sealed)} images).")
    else:
        with open(sealed_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "class", "split", "source_file"])
            w.writerows(sorted(ext_rows))
        print(f"Froze the personal/web dev+final assignment in {sealed_path}.")

    # ---------- 7. new multi-source photos, split by session folder ----------
    n_old_jobs = len(jobs)
    new_cols = add_new_photos(project, blocked, stats, report, jobs)
    new_jobs = jobs[n_old_jobs:]

    if new_cols:
        print("\nNew photos kept per session folder (removed = failed a leak/duplicate check):")
        print(f"{'class':<14}" + "".join(f"{k:>15}" for k in new_cols))
        for c in CLASSES:
            print(f"{c:<14}" + "".join(f"{stats[c][k]:>15}" for k in new_cols))
        new_lines = [r for r in report if r.startswith(tuple(f"[{t} " for t, _ in NEW_SOURCES))]
        for r in new_lines:
            print("  " + r)
    else:
        print("No new photos found (Dataset/own_photos_2/, Dataset/family_photos/).")
    if args.check_only:
        print("\n--check-only: nothing written.")
        return

    # ---------- 8. write processed/ (only now is the old folder deleted) ----------
    if out.exists():
        _rmtree_retry(out)  # processed/ is generated output only
    out.mkdir(parents=True, exist_ok=True)
    if use_frozen:
        for sp in OLD_SPLITS:
            shutil.copytree(frozen / sp, out / sp)
        shutil.copy2(frozen / "sample_grid.png", out / "sample_grid.png")
    else:
        for f, rel, c, sp in jobs[:n_old_jobs]:
            process_and_save(f, out / rel)
    for f, rel, c, sp in new_jobs:
        process_and_save(f, out / rel)
    manifest = old_rows + [row(*j) for j in new_jobs]

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "split", "source_file"])
        w.writerows(manifest)
    (out / "removed_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_counts(out, stats, new_cols)
    if not use_frozen:
        sample_grid(out, rng)

    print("\nclass          used  train  val  test  own_dev  own_final  web_dev  web_final")
    for c in CLASSES:
        s = stats[c]
        print(f"{c:<14}{s['used']:>5}{s['train']:>7}{s['val']:>5}{s['test']:>6}{s['own_dev']:>9}{s['own_final']:>11}"
              f"{s['web_dev']:>9}{s['web_final']:>11}")
    print(f"\nWrote everything to {out} ({len(manifest)} images)")
    print("own_final, web_final and every *_test folder of the new photos are sealed: "
          "evaluate on them once, at the very end.")


if __name__ == "__main__":
    main()
