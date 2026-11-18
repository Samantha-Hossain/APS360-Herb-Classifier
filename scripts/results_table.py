"""
results_table.py  --  collects results/*.json into one comparison table.

Writes results/results_table.md (readable) and results/results_table.tex (booktabs, for the report).
Columns: accuracy / macro-F1 on validation, test and external dev (own + web photos), plus parameters.
Usage (from the Project folder):  python scripts/results_table.py
"""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
MODELS = [  # (json name, label in table)
    ("hog_svm", "HOG + SVM (baseline 1)"),
    ("resnet18", "ResNet-18 fine-tuned (baseline 2)"),
    ("twobranch", "Two-branch CNN (primary)"),
    ("twobranch_texture_only", "  ablation: texture branch only"),
    ("twobranch_global_only", "  ablation: global branch only"),
    ("twobranch_strongaug", "  strong augmentation"),
]
SPLITS = [("val", "Val"), ("test", "Test"), ("external_dev", "Own+web")]


def fmt_params(n):
    return "--" if not n else (f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k")


def main():
    rows = []
    for name, label in MODELS:
        f = RESULTS / f"{name}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        m = r["metrics"]
        cells = [(m[s]["accuracy"], m[s]["macro_f1"]) if s in m else (None, None) for s, _ in SPLITS]
        rows.append((label, cells, r.get("n_params")))

    md = ["| Model | Params | " + " | ".join(f"{h} acc | {h} F1" for _, h in SPLITS) + " |",
          "|---" * (2 + 2 * len(SPLITS)) + "|"]
    for label, cells, n in rows:
        md.append(f"| {label.strip()} | {fmt_params(n)} | " +
                  " | ".join(f"{a:.3f} | {b:.3f}" if a is not None else "-- | --" for a, b in cells) + " |")
    (RESULTS / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = ["\\begin{tabular}{lr" + "cc" * len(SPLITS) + "}", "\\toprule",
           " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for _, h in SPLITS) + " \\\\",
           "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(SPLITS))),
           "Model & Params & " + " & ".join("Acc & F1" for _ in SPLITS) + " \\\\", "\\midrule"]
    for label, cells, n in rows:
        lab = label.replace("  ", "\\quad ").replace("+", "$+$")
        tex.append(f"{lab} & {fmt_params(n)} & " +
                   " & ".join(f"{a:.2f} & {b:.2f}" if a is not None else "-- & --" for a, b in cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (RESULTS / "results_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("\nWrote results/results_table.md and results/results_table.tex")


if __name__ == "__main__":
    main()
