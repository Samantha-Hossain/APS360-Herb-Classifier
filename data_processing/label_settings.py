"""
label_settings.py  --  records the SETTING (surface + arrangement) of every new personal photo in
Dataset/own_photos_2/settings.csv, so that split_new_photos.py can split by setting.

The photos of 2026-12-02 were taken herb by herb, about one second apart, so capture-time gaps cannot
separate the settings. Each herb was photographed on three surfaces (brown wooden table, white speckled
countertop, black table), each time as a bundle (in its package or as a bunch) and loose (single sprigs
or stalks). The ranges below were read by eye from contact sheets of each herb's photos in capture-time
order (photo numbers 1..N; ties in capture time are ordered by file name) and confirmed by the photographer.
Only the background and arrangement were labelled; no model had seen these photos.

Usage (from the Project folder):
    python data_processing/label_settings.py            # write Dataset/own_photos_2/settings.csv
    python data_processing/label_settings.py --sheets   # also write numbered contact sheets for checking
                                                        #   (Dataset/own_photos_2_sheets/)
"""
import argparse
import csv
from pathlib import Path

from split_new_photos import CLASSES, EXTS, capture_time

# herb -> list of (first photo, last photo, surface, arrangement), photo numbers in capture-time order
RANGES = {
    "basil": [(1, 13, "wood", "bundle"), (14, 27, "white", "bundle"), (28, 45, "black", "bundle"),
              (46, 62, "wood", "loose"), (63, 83, "white", "loose"), (84, 102, "black", "loose")],
    "dill": [(1, 7, "wood", "bundle"), (8, 26, "wood", "loose"), (27, 39, "white", "bundle"),
             (40, 62, "white", "loose"), (63, 81, "black", "bundle"), (82, 96, "black", "loose")],
    "rosemary": [(1, 28, "wood", "bundle"), (29, 50, "wood", "loose"), (51, 73, "white", "bundle"),
                 (74, 107, "white", "loose"), (108, 130, "black", "bundle"), (131, 156, "black", "loose"),
                 (157, 158, "black", "bundle")],
    "green_onion": [(1, 11, "wood", "bundle"), (12, 24, "white", "bundle"), (25, 42, "black", "bundle"),
                    (43, 50, "black", "loose"), (51, 62, "white", "loose"), (63, 71, "wood", "loose")],
}


def ordered_photos(folder, c):
    d = folder / c
    files = [p for p in (d.rglob("*") if d.is_dir() else []) if p.suffix.lower() in EXTS]
    return [p for _, p in sorted((capture_time(p)[0], p) for p in files)]


def main():
    project = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(project / "Dataset" / "own_photos_2"))
    ap.add_argument("--sheets", action="store_true", help="write numbered contact sheets to check the ranges")
    args = ap.parse_args()
    folder = Path(args.folder)

    rows = []
    for c in CLASSES:
        photos = ordered_photos(folder, c)
        ranges = RANGES.get(c, [])
        if not photos and not ranges:
            continue
        covered = sorted(k for a, b, _, _ in ranges for k in range(a, b + 1))
        if covered != list(range(1, len(photos) + 1)):
            raise SystemExit(f"{c}: the ranges cover photos {covered[:1]}..{covered[-1:]} ({len(covered)} numbers) "
                             f"but the folder has {len(photos)} photos: update RANGES (photos added or removed?).")
        for a, b, surface, arrangement in ranges:
            for k in range(a, b + 1):
                p = photos[k - 1]
                rows.append([p.relative_to(folder).as_posix(), c, k, capture_time(p)[0].isoformat(sep=" "),
                             surface, arrangement])
        if args.sheets:
            from PIL import Image, ImageDraw, ImageOps
            out = folder.parent / (folder.name + "_sheets")
            out.mkdir(exist_ok=True)
            cols, n = 14, len(photos)
            sheet = Image.new("RGB", (cols * 112, ((n + cols - 1) // cols) * 124), "white")
            draw = ImageDraw.Draw(sheet)
            for k, p in enumerate(photos):
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                im.thumbnail((110, 110))
                x, y = (k % cols) * 112, (k // cols) * 124
                sheet.paste(im, (x + 1, y + 12))
                draw.text((x + 2, y), str(k + 1), fill="black")
            sheet.save(out / f"{c}.jpg", quality=80)

    with open(folder / "settings.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "photo_no", "taken", "surface", "arrangement"])
        w.writerows(rows)
    print(f"Wrote {folder / 'settings.csv'} ({len(rows)} photos).")


if __name__ == "__main__":
    main()
