"""
run_queue.py  --  runs the remaining final-report training runs one after another (CPU, about 4 hours),
so they can be started with ONE command and left in the background.

Each run writes its usual results/<name>.* files plus a log results/<name>.log. A run whose
results/<name>.json already exists is skipped (so the queue can be restarted after an interruption
without repeating finished runs); a failed run is reported and the queue continues with the next one.

Queue A (needed for 3-seed mean +- std):  two-branch seed 2, ResNet-18 seeds 1 and 2.
Queue B (one tuning round, from scratch, seed 42): strong augmentation; 60 epochs instead of 40.
No sealed split is evaluated by any of these runs.

Usage (from the Project folder, in the aps360 environment):
    python models/run_queue.py            # run everything
    python models/run_queue.py --list     # only show what would run / be skipped
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"

# (result name, script, extra arguments); the names must match what the scripts write
QUEUE = [
    ("twobranch_multicrop_final_seed2", "train_twobranch.py", ["--seed", "2"]),
    ("resnet18_final_seed1", "train_resnet18.py", ["--seed", "1"]),
    ("resnet18_final_seed2", "train_resnet18.py", ["--seed", "2"]),
    ("twobranch_strongaug_multicrop_final", "train_twobranch.py", ["--aug", "strong"]),
    ("twobranch_multicrop_final_ep60", "train_twobranch.py", ["--epochs", "60"]),
    # seed 2 was stopped by patience 10 at epoch 24 after a noisy ext_val spike; seeds 42 and 1 never
    # triggered early stopping, so this rerun gives all three seeds the same rule: 40 epochs, best checkpoint
    ("twobranch_multicrop_final_pat40_seed2", "train_twobranch.py", ["--seed", "2", "--patience", "40"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="show the queue and exit")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    todo = [(n, s, a) for n, s, a in QUEUE if not (RESULTS / f"{n}.json").exists()]
    for n, s, a in QUEUE:
        print(f"  {'run ' if (n, s, a) in todo else 'skip'}  {n:40s} python models/{s} {' '.join(a)}")
    if args.list or not todo:
        return

    start, summary = time.time(), []
    print(f"\nStarted {time.strftime('%H:%M')}, {len(todo)} runs. Logs: results/<name>.log\n", flush=True)
    for n, s, a in todo:
        t = time.time()
        print(f"[{time.strftime('%H:%M')}] {n} ...", flush=True)
        with open(RESULTS / f"{n}.log", "w") as log:
            code = subprocess.call([sys.executable, "-u", str(PROJECT / "models" / s), *a],
                                   cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        ok = code == 0 and (RESULTS / f"{n}.json").exists()
        status = "ok" if ok else (f"FAILED (exit {code})" if code else "FAILED (no results file: name mismatch?)")
        print(f"[{time.strftime('%H:%M')}] {n}: {status}, {(time.time() - t) / 60:.0f} min", flush=True)
        summary.append((n, status))

    print(f"\nAll done at {time.strftime('%H:%M')} ({(time.time() - start) / 3600:.1f} h).")
    for n, status in summary:
        print(f"  {status:8s} {n}")


if __name__ == "__main__":
    main()
