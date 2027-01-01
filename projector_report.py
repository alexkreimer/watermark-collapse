"""Validate six projector runs and report linear probes at each layer."""

import argparse
import csv
from math import isclose
from statistics import mean

steps = (0, 1, 200, 500, 1000, 2000, 3000, 4000, 6000, 9000, 12000)
layers = ("conv", "backbone", "projector")
modes = ("fresh", "repeat")


def load(raw=False):
    rows = {}
    paths = (
        [f"runs/head-{m}-{i}-12000.csv" for m in modes for i in range(3)]
        if raw
        else ["results/projector.csv"]
    )
    for path in paths:
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["mode"], int(row["seed"]), int(row["step"]), row["layer"])
                if key in rows:
                    raise ValueError(f"Duplicate {key}")
                if key[2]:
                    assert isclose(
                        float(row["loss"]),
                        0.98 * float(row["inv"]) + 0.02 * float(row["sigreg"]),
                        rel_tol=3e-6,
                    )
                rows[key] = row
    required = {
        (m, i, s, l) for m in modes for i in range(3) for s in steps for l in layers
    }
    if rows.keys() != required:
        raise ValueError("Expected six complete training logs")
    for i in range(3):
        for l in layers:
            for k in ("accuracy", "same_image", "same_overlay"):
                assert rows["fresh", i, 0, l][k] == rows["repeat", i, 0, l][k]
    if raw:
        with open("runs/projector.csv", "w") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(next(iter(rows.values()))), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows.values())
    return rows


def values(rows, m, s, l, k="accuracy"):
    return [float(rows[m, i, s, l][k]) for i in range(3)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", action="store_true")
    rows = load(p.parse_args().runs)
    print(
        "mode step layer | accuracy by seed | mean accuracy | same image | same watermark"
    )
    for m in modes:
        for s in (0, 1000, 3000, 6000, 12000):
            for l in layers:
                a = values(rows, m, s, l)
                print(
                    m,
                    s,
                    l,
                    "|",
                    *(f"{v:.1%}" for v in a),
                    "|",
                    f"{mean(a):.2%}",
                    *(
                        f"| {mean(values(rows, m, s, l, k)):.5f}"
                        for k in ("same_image", "same_overlay")
                    ),
                )
