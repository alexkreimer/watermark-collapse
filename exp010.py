"""Fieldnotes EXP-010. Freeze predictions before running any new training."""

import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from projector import run
from train import forward, np, overlay, train, x

PRED = Path("results/exp010_predictions.csv")
OUT = Path("results/exp010.csv")
DISCOVERY = [(i, i) for i in range(3)]
HOLDOUT = [(i, i) for i in range(3, 19)]
SWAPS = [(0, 1), (1, 0), (2, 1), (1, 2)]
FIELDS = [
    "base",
    "conv1",
    "source",
    "step",
    "layer",
    "loss",
    "inv",
    "sigreg",
    "accuracy",
    "same_image",
    "same_overlay",
]


def predict(b, c):
    rng = np.random.default_rng(b)
    W = [
        (rng.standard_normal((n, d)) * np.sqrt(2 / n)).astype("f")
        for n, d in [(4, 8), (32, 12), (192, 16)]
    ]
    if c != b:
        W[0] = (
            np.random.default_rng(c).standard_normal((4, 8)) * np.sqrt(2 / 4)
        ).astype("f")
    marks = overlay(train, "repeat").astype("f")
    a = (0.6 * x[train] - 0.2).astype("f")
    h = forward(a + marks, W)[0]
    mark_change = np.mean((h - forward(a + np.roll(marks, 1, 0), W)[0]) ** 2)
    digit_change = np.mean((h - forward(np.roll(a, 1, 0) + marks, W)[0]) ** 2)
    ratio = mark_change / digit_change
    dc = (W[0].sum(0) ** 2).sum() / (4 * (W[0] ** 2).sum())
    return [
        b,
        c,
        mark_change,
        digit_change,
        ratio,
        int(ratio >= 0.12110),
        dc,
        int(dc >= 0.18950),
    ]


def fit(pair):
    b, c = pair
    records = []
    for _, _, step, layer, *values in run(
        b, "repeat", 12000, stream=0, head_seed=1, conv1_seed=c if b != c else None
    ):
        records.append([b, c, "heldout" if b == c else "swap", step, layer, *values])
    with open(f"runs/exp010-{b}-{c}.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(records)
    return records


def main():
    with PRED.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "base",
                "conv1",
                "mark_mse",
                "digit_mse",
                "ratio",
                "predict_collapse",
                "dc_energy",
                "dc_predict",
            ]
        )
        w.writerows(predict(*p) for p in DISCOVERY + HOLDOUT + SWAPS)
    digest = hashlib.sha256(PRED.read_bytes()).hexdigest()
    print("Frozen forecasts SHA256", digest, flush=True)
    with open("results/exp009.csv") as f:
        rows = [
            [int(b), int(b), "discovery", int(step), *vals]
            for b, h, s, source, step, *vals in list(csv.reader(f))[1:]
            if h == "1" and s == "0"
        ]
    assert len(rows) == 99
    Path("runs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(fit, p): p for p in SWAPS + HOLDOUT}
        for i, job in enumerate(as_completed(jobs), 1):
            part = job.result()
            print(i, jobs[job], round(100 * part[-2][8], 2), flush=True)
            rows.extend(part)
    assert hashlib.sha256(PRED.read_bytes()).hexdigest() == digest
    assert len(rows) == len({(r[0], r[1], r[3], r[4]) for r in rows}) == 759
    with OUT.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(sorted(rows))


if __name__ == "__main__":
    main()
