"""
split_new_photos.py  --  assigns new personal photos to train / val / test BY PHOTO SESSION.

You only sort photos by herb:  Dataset/own_photos_2/<class>/*.jpg   (basil, bay_leaf, dill, rosemary,
green_onion). Nothing is moved or copied: the assignment is written to Dataset/own_photos_2/sessions.csv
and build_dataset.py reads it.

Why sessions and not single photos: shots of the same bunch in the same setting are near-copies. A random
per-photo split would put almost the same image in training and in test. Instead:
  1. Every photo's capture time is read (EXIF DateTimeOriginal; fallback: the phone's file name
     YYYYMMDD_HHMMSS; last resort: file modification time, with a warning).
  2. All photos (all herbs together) are sorted by time. A pause longer than --gap minutes starts a new
     SESSION. Shooting setting by setting (all five herbs on the counter, then all five on the board, ...)
     makes one session = one setting.
  3. Whole sessions are assigned to train / val / test so that EVERY herb is as close as possible to the
     target fractions (default 60 / 15 / 25), with every herb present in val and test. The search only
     uses the photo COUNTS per session, never the image content, so the choice of test settings cannot
     be influenced by how hard they look.
  4. The assignment is FROZEN in sessions.csv. Rerunning never moves an assigned photo. Photos added
     later join their session if taken within --gap of it, otherwise they form new sessions that are
     assigned the same way (taking the existing counts into account).

SETTINGS MODE: if <folder>/settings.csv exists (written by label_settings.py: surface + arrangement of
every photo), the split is by SETTING instead of by capture-time session: whole settings go to a split
by rule, e.g.  --test black --val white/bundle   (everything else -> train). Use this when the photos
were taken herb by herb without pauses between settings. Frozen in the same way.

Photos sent through WhatsApp lose their capture time (and are recompressed): the script stops and says so.
Ask for them to be sent as a Document (original file), or sort test-only photos by hand into
<folder>/test/<class>/ (build_dataset.py reads that layout without this script).

Usage (from the Project folder):
    python data_processing/split_new_photos.py --dry-run   # show the sessions and the proposed split
    python data_processing/split_new_photos.py             # write sessions.csv
    python data_processing/split_new_photos.py --folder Dataset/family_photos   # parents' photos (if multi-herb)
    python data_processing/build_dataset.py --check-only   # then build as usual
"""
import argparse
import csv
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["basil", "bay_leaf", "dill", "rosemary", "green_onion"]
SPLITS = ["train", "val", "test"]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
EXHAUSTIVE_MAX = 12          # up to this many new sessions: try every assignment (3^12 = 531k)
MIN_FOR_PENALTY = 4          # a herb with at least this many photos must appear in val and in test


def capture_time(path):
    """(datetime, how) for a photo."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            for value in (exif.get_ifd(0x8769).get(36867), exif.get(306)):   # DateTimeOriginal, DateTime
                if value:
                    return datetime.strptime(str(value).strip()[:19], "%Y:%m:%d %H:%M:%S"), "exif"
    except Exception:
        pass
    m = re.search(r"(20\d{6})[_-]?(\d{6})", path.name)
    if m:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"), "file name"
    return datetime.fromtimestamp(path.stat().st_mtime), "file time"


def best_assignment(new_counts, base, targets, seed):
    """new_counts: S x C photo counts of the new sessions; base: 3 x C counts already assigned.
    Returns the split index (0 train, 1 val, 2 test) for each new session."""
    S = len(new_counts)
    if S <= EXHAUSTIVE_MAX:
        combos = np.array(list(product(range(3), repeat=S)), dtype=np.int8)
    else:
        rng = np.random.default_rng(seed)
        combos = rng.integers(0, 3, size=(300_000, S), dtype=np.int8)
    totals = np.stack([(combos == k).astype(np.float64) @ new_counts + base[k] for k in range(3)], axis=1)  # N x 3 x C
    n = totals.sum(1)                                                       # N x C (same for every row)
    present = n[0] > 0
    share = totals[:, :, present] / n[0, present]
    score = ((share - np.asarray(targets)[None, :, None]) ** 2).sum((1, 2))
    big = n[0] >= MIN_FOR_PENALTY
    score += 10.0 * (totals[:, 1:, :][:, :, big] == 0).sum((1, 2))         # herb missing from val or test
    score += 100.0 * ((totals.sum(2) == 0).sum(1))                          # a split with no photos at all
    return combos[int(np.argmin(score))].tolist()


def split_by_settings(folder, photos, out_csv, args):
    """Settings mode: whole settings (surface[/arrangement]) -> test / val by rule, the rest -> train."""
    with open(folder / "settings.csv", newline="") as fh:
        label = {r["file"]: r for r in csv.DictReader(fh)}
    unlabelled = [p for t, c, p, h in photos if p not in label]
    if unlabelled:
        raise SystemExit(f"{len(unlabelled)} photos have no setting in settings.csv (e.g. {unlabelled[:3]}): "
                         "update data_processing/label_settings.py and rerun it.")
    if not args.test:
        raise SystemExit("Settings mode: give the test settings, e.g. --test black --val white/bundle")

    def matches(spec, r):
        surface, _, arrangement = spec.partition("/")
        return r["surface"] == surface and (not arrangement or r["arrangement"] == arrangement)

    def split_for(r):
        if any(matches(s, r) for s in args.test):
            return "test"
        return "val" if any(matches(s, r) for s in args.val) else "train"

    setting = {p: f"{label[p]['surface']}/{label[p]['arrangement']}" for t, c, p, h in photos}
    split_of = {p: split_for(label[p]) for t, c, p, h in photos}

    if out_csv.exists():   # frozen: an assigned photo may never move
        with open(out_csv, newline="") as fh:
            old = {r["file"]: r["split"] for r in csv.DictReader(fh)}
        moved = [p for p in old if p in split_of and old[p] != split_of[p]]
        if moved:
            raise SystemExit(f"STOPPED: this rule would move {len(moved)} already-assigned photos "
                             f"(e.g. {moved[:3]}); the split in {out_csv.name} is frozen.")

    print(f"\nSettings (test: {' '.join(args.test)}; val: {' '.join(args.val) or '-'}; everything else: train):")
    print(f"{'setting':<16}{'split':<7}" + "".join(f"{c:>12}" for c in CLASSES))
    for s in sorted(set(setting.values())):
        n = Counter(c for t, c, p, h in photos if setting[p] == s)
        sp = next(split_of[p] for t, c, p, h in photos if setting[p] == s)
        print(f"{s:<16}{sp:<7}" + "".join(f"{n[c]:>12}" for c in CLASSES))
    print(f"\n{'split':<8}" + "".join(f"{c:>12}" for c in CLASSES) + f"{'total':>8}")
    for sp in SPLITS:
        n = Counter(c for t, c, p, h in photos if split_of[p] == sp)
        print(f"{sp:<8}" + "".join(f"{n[c]:>12}" for c in CLASSES) + f"{sum(n.values()):>8}")
    tot = Counter(c for t, c, p, h in photos)
    print(f"{'(share)':<8}" + "".join("{:>12}".format("/".join(
        f"{100 * sum(1 for t, cc, p, h in photos if cc == c and split_of[p] == sp) / tot[c]:.0f}" for sp in SPLITS)
        if tot[c] else "-") for c in CLASSES) + "   (train/val/test %)")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "taken", "session", "split"])
        for t, c, p, h in sorted(photos, key=lambda x: x[2]):
            w.writerow([p, c, t.isoformat(sep=" "), setting[p], split_of[p]])
    print(f"\nWrote {out_csv} ({len(photos)} photos). This assignment is now frozen.")
    print("Next: python data_processing/build_dataset.py --check-only")


def main():
    ap = argparse.ArgumentParser()
    project = Path(__file__).resolve().parent.parent
    ap.add_argument("--folder", default=str(project / "Dataset" / "own_photos_2"))
    ap.add_argument("--gap", type=float, default=3.0, help="minutes without a photo that start a new session")
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.60, 0.15, 0.25], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="print sessions and the proposed split; write nothing")
    ap.add_argument("--allow-file-time", action="store_true",
                    help="accept photos without capture time (their file modification time is used)")
    ap.add_argument("--test", nargs="*", default=[], metavar="SURFACE[/ARRANGEMENT]",
                    help="settings mode: settings that form the test split, e.g. black")
    ap.add_argument("--val", nargs="*", default=[], metavar="SURFACE[/ARRANGEMENT]",
                    help="settings mode: settings that form the validation split, e.g. white/bundle")
    args = ap.parse_args()
    folder = Path(args.folder)
    if folder.name in ("own_photos", "web_test"):
        raise SystemExit("own_photos/ and web_test/ are the sealed progress-report sets: never split them again.")
    if any((folder / s).is_dir() for s in SPLITS):
        raise SystemExit(f"{folder} already uses train/val/test folders; this script is for <class>/ folders.")
    out_csv = folder / "sessions.csv"

    photos = []   # (time, class, relative path, how)
    for c in CLASSES:
        d = folder / c
        for p in sorted(q for q in (d.rglob("*") if d.is_dir() else []) if q.suffix.lower() in EXTS):
            t, how = capture_time(p)
            photos.append((t, c, p.relative_to(folder).as_posix(), how))
    if not photos:
        raise SystemExit(f"No photos found in {folder}/<class>/ (classes: {CLASSES}).")
    if (folder / "settings.csv").exists():
        return split_by_settings(folder, photos, out_csv, args)
    if args.test or args.val:
        raise SystemExit("--test/--val need settings.csv (run data_processing/label_settings.py first).")
    hows = Counter(h for *_, h in photos)
    no_time = [p for t, c, p, h in photos if h == "file time"]
    if no_time:
        whatsapp = [p for p in no_time if re.search(r"-WA\d+", p)]
        msg = (f"{len(no_time)} of {len(photos)} photos have no capture time (e.g. {no_time[:3]}), so their "
               "sessions cannot be found (the file time is usually the download time).")
        if whatsapp:
            msg += (f"\n{len(whatsapp)} look like WhatsApp photos: WhatsApp removes the capture time and recompresses "
                    "the image. Ask the sender to attach them as a DOCUMENT (paperclip -> Document -> pick the photos), "
                    "which sends the original files, or put test-only photos by hand into <folder>/test/<class>/.")
        if not args.allow_file_time:
            raise SystemExit("STOPPED: " + msg + "\n(--allow-file-time uses the file times anyway.)")
        print("WARNING: " + msg)

    old = {}
    if out_csv.exists():
        with open(out_csv, newline="") as fh:
            old = {r["file"]: r for r in csv.DictReader(fh)}
        gone = [f for f in old if not (folder / f).exists()]
        if gone:
            print(f"NOTE: {len(gone)} photos in sessions.csv no longer exist (kept out): {gone[:3]}")
        moved = [p for t, c, p, h in photos if p in old and old[p]["class"] != c]
        if moved:
            raise SystemExit(f"Photos changed class folder since the split was frozen: {moved[:5]}")

    # sessions of the already-assigned photos (time span + split)
    old_sessions = defaultdict(list)
    for t, c, p, h in photos:
        if p in old:
            old_sessions[int(old[p]["session"])].append(t)
    gap = timedelta(minutes=args.gap)
    old_span = {s: (min(ts), max(ts)) for s, ts in old_sessions.items()}
    old_split = {int(r["session"]): r["split"] for r in old.values()}

    # new photos: join an existing session if within the gap, else cluster into new sessions
    session_of, new_ids, next_id = {}, [], max(old_split, default=0) + 1
    last_t, cur = None, None
    for t, c, p, h in sorted(photos):
        if p in old:
            session_of[p] = int(old[p]["session"])
            continue
        near = [s for s, (a, b) in old_span.items() if a - gap <= t <= b + gap]
        if near:
            session_of[p] = near[0]
            continue
        if cur is None or t - last_t > gap:
            cur, next_id = next_id, next_id + 1
            new_ids.append(cur)
        session_of[p] = cur
        last_t = t

    split_of = dict(old_split)
    if new_ids:
        counts = np.zeros((len(new_ids), len(CLASSES)))
        base = np.zeros((3, len(CLASSES)))
        idx = {s: i for i, s in enumerate(new_ids)}
        for t, c, p, h in photos:
            s = session_of[p]
            if s in idx:
                counts[idx[s], CLASSES.index(c)] += 1
            else:
                base[SPLITS.index(split_of[s]), CLASSES.index(c)] += 1
        total_sessions = len(new_ids) + len(old_split)
        if total_sessions < 3:
            raise SystemExit(f"Only {total_sessions} session(s) found (gap {args.gap} min). Train, val and test need "
                             "at least one session each: photograph more settings, or lower --gap if separate "
                             "settings were merged.")
        fr = np.asarray(args.fractions) / sum(args.fractions)
        for s, k in zip(new_ids, best_assignment(counts, base, fr, args.seed)):
            split_of[s] = SPLITS[k]

    # ---------- report ----------
    by_session = defaultdict(list)
    for t, c, p, h in photos:
        by_session[session_of[p]].append((t, c))
    print(f"\nSessions (a pause of more than {args.gap:g} min starts a new one):")
    print(f"{'session':>7}  {'from':<16} {'to':<5} {'split':<6}" + "".join(f"{c:>12}" for c in CLASSES) + "   ")
    for s in sorted(by_session, key=lambda s: min(t for t, _ in by_session[s])):
        ts = [t for t, _ in by_session[s]]
        n = Counter(c for _, c in by_session[s])
        tag = "" if s in old_split else "  (new)"
        print(f"{s:>7}  {min(ts):%Y-%m-%d %H:%M} {max(ts):%H:%M} {split_of[s]:<6}"
              + "".join(f"{n[c]:>12}" for c in CLASSES) + tag)
    print(f"\n{'split':<8}" + "".join(f"{c:>12}" for c in CLASSES) + f"{'total':>8}")
    for sp in SPLITS:
        n = Counter(c for t, c, p, h in photos if split_of[session_of[p]] == sp)
        print(f"{sp:<8}" + "".join(f"{n[c]:>12}" for c in CLASSES) + f"{sum(n.values()):>8}")
    tot = Counter(c for _, c, _, _ in photos)
    print(f"{'(share)':<8}" + "".join(
        "{:>12}".format("/".join(f"{100 * sum(1 for t, cc, p, h in photos if cc == c and split_of[session_of[p]] == sp) / tot[c]:.0f}"
                                 for sp in SPLITS) if tot[c] else "-") for c in CLASSES) + "   (train/val/test %)")

    if args.dry_run:
        print("\n--dry-run: nothing written. Check that each session is one setting, then run without --dry-run.")
        return
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "taken", "session", "split"])
        for t, c, p, h in sorted(photos, key=lambda x: x[2]):
            w.writerow([p, c, t.isoformat(sep=" "), session_of[p], split_of[session_of[p]]])
    print(f"\nWrote {out_csv} ({len(photos)} photos). This assignment is now frozen.")
    print("Next: python data_processing/build_dataset.py --check-only")


if __name__ == "__main__":
    main()
