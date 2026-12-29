"""Summarize the two arms, and optionally rebuild the results file from runs."""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import mean

STEPS = (1, 200, 500, 1000, 2000, 3000, 4000, 6000, 9000, 12000)
MODES = ("fresh", "repeat")
COLUMNS = ("loss", "inv", "sigreg", "accuracy", "same_image", "same_overlay")


def load(paths):
    rows = {}
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                key = r["mode"], int(r["seed"]), int(r["step"])
                assert key not in rows
                values = tuple(float(r[k]) for k in COLUMNS)
                assert isclose(
                    values[0], 0.98 * values[1] + 0.02 * values[2], rel_tol=2e-6
                )
                rows[key] = values
    assert set(rows) == {(m, i, s) for m in MODES for i in range(3) for s in STEPS}, (
        "Expected six completed runs"
    )
    return rows


def average(rows, mode, step):
    return tuple(map(mean, zip(*(rows[mode, i, step] for i in range(3)))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs",
        action="store_true",
        help="Read the six new training logs and save a merged CSV under runs/",
    )
    args = parser.parse_args()
    if args.runs:
        rows = load(
            [Path(f"runs/lejepa-{m}-{i}-12000.csv") for m in MODES for i in range(3)]
        )
        with open("runs/lejepa.csv", "w") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["mode", "seed", "step", *COLUMNS])
            for key in sorted(rows):
                out.writerow([*key, *rows[key]])
    else:
        rows = load(["results/lejepa.csv"])
    print("mode step", *COLUMNS)
    for step in STEPS:
        for m in MODES:
            print(m, step, *(round(a, 6) for a in average(rows, m, step)))
