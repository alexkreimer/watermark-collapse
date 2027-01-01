"""Score EXP-010. No tuning on held-out outcomes."""

import csv
import math
from itertools import combinations
from statistics import correlation, mean


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def ranks(xs):
    return [sum(b < a for b in xs) + 0.5 * sum(b == a for b in xs) for a in xs]


def auc(scores, labels):
    pairs = [
        (a, b)
        for a, ya in zip(scores, labels)
        if ya
        for b, yb in zip(scores, labels)
        if not yb
    ]
    return mean(float(a > b) + 0.5 * (a == b) for a, b in pairs) if pairs else math.nan


def main(cutoff=0.20):
    pred = {
        (int(r["base"]), int(r["conv1"])): r
        for r in load("results/exp010_predictions.csv")
    }
    measurements = load("results/exp010.csv")
    assert len(measurements) == 759
    for r in measurements:
        if int(r["step"]):
            assert math.isclose(
                float(r["loss"]),
                0.98 * float(r["inv"]) + 0.02 * float(r["sigreg"]),
                rel_tol=3e-6,
            )
    final = {
        (int(r["base"]), int(r["conv1"])): float(r["accuracy"])
        for r in measurements
        if r["layer"] == "backbone" and r["step"] == "12000"
    }
    assert final.keys() == pred.keys()
    seeds = list(range(3, 19))
    y = [final[i, i] for i in seeds]
    actual = [v <= cutoff for v in y]
    print(
        "Held-out accuracy by seed (%)",
        dict(zip(seeds, [round(v * 100, 2) for v in y])),
    )
    print(
        "Collapse count",
        sum(actual),
        "majority accuracy",
        max(mean(actual), 1 - mean(actual)),
    )
    for col, decision in [("ratio", "predict_collapse"), ("dc_energy", "dc_predict")]:
        scores = [float(pred[i, i][col]) for i in seeds]
        guess = [bool(int(pred[i, i][decision])) for i in seeds]
        correct = [p == a for p, a in zip(guess, actual)]
        for kind in (True, False):
            print(
                "Actual collapse" if kind else "Actual retention",
                [i for i, a in zip(seeds, actual) if a == kind],
            )
        print(
            col,
            "misses",
            [i for i, c in zip(seeds, correct) if not c],
            "accuracy",
            mean(correct),
            "rank correlation with final digit accuracy",
            correlation(ranks(scores), ranks(y)),
        )
        if len(set(actual)) == 2:
            bal = mean(
                mean(c for c, a in zip(correct, actual) if a == label)
                for label in [True, False]
            )
            area = auc(scores, actual)
            print(
                "balanced accuracy",
                bal,
                "AUC",
                area,
                "criterion",
                min(area, bal) >= 0.75 and min(sum(actual), 16 - sum(actual)) >= 3,
            )
            # Exact one-sided random-label check conditional on the observed class balance.
            rs = ranks(scores)
            observed = sum(r for r, a in zip(rs, actual) if a)
            print(
                "one-sided AUC permutation p",
                mean(sum(c) >= observed for c in combinations(rs, sum(actual))),
            )
    for (b, c), acc in final.items():
        if b != c:
            print(
                "Base",
                b,
                "Conv1",
                c,
                "Accuracy",
                acc,
                "matches donor class",
                (acc <= cutoff) == (final[c, c] <= cutoff),
            )


if __name__ == "__main__":
    main()
    print("Exploratory sensitivity check, 15% cutoff")
    main(0.15)
