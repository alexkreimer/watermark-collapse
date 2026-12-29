"""Summarize the published checkpoints and optionally compare a rerun."""

import csv
import sys
from statistics import mean


def read(path):
    rows = {}
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["shift"]), row["mode"], int(row["step"]), int(row["seed"])
            if key in rows:
                raise ValueError(f"Duplicate checkpoint {key}")
            rows[key] = tuple(
                float(row[name])
                for name in ("loss", "accuracy", "same_image", "same_overlay")
            )
    return rows


reference = read("results/checkpoints.csv")


def average(shift, mode, step):
    values = [reference[shift, mode, step, seed] for seed in range(3)]
    return tuple(map(mean, zip(*values)))


if __name__ == "__main__":
    print("shift  mode      step    loss    accuracy  same image  same mark")
    for shift, mode, step in sorted({key[:3] for key in reference}):
        loss, acc, image, mark = average(shift, mode, step)
        if step in (6000, 12000):
            print(
                f"{shift:5}  {mode:7} {step:6}  {loss:6.3f}    {acc:6.2%}  {image:10.4f}  {mark:9.4f}"
            )
    for path in sys.argv[1:]:
        rows = read(path)
        if not rows:
            raise ValueError(f"Empty run {path}")
        errors = [
            tuple(abs(a - b) for a, b in zip(values, reference[key]))
            for key, values in rows.items()
        ]
        print(
            path,
            len(rows),
            "checkpoints. Max absolute differences in column order",
            tuple(map(max, zip(*errors))),
        )
