"""Report held-out accuracies by watermark ID overlap with probe fitting data."""
from pathlib import Path
import json
import sys
import numpy as np


def compare(folder, prefix=""):
    rows = json.loads((folder / (prefix+"scores.json")).read_text())["metrics"]
    with np.load(folder / (prefix+"predictions.npz")) as data:
        n = rows[0]["n"]
        bits = data["bits"]
        marks = set(map(tuple, bits[:-n]))
        shared = np.array([tuple(row) in marks for row in bits[-n:]])
        assert len(shared) == 397 and shared.sum() == 188
        for family in ("linear", "nonlinear"):
            for signal in ("digit", "bit"):
                target = data[signal+"s"][-n:]
                correct = []
                for row in rows:
                    if row["probe"] != family:
                        continue
                    key = f"B{row['backbone']}_{family}_{row['seed']}_0_{signal}"
                    hit = (data[key] == target).reshape(n, -1).mean(axis=1)
                    assert abs(hit.mean() - row[signal+"_accuracy"]) < 1e-12
                    correct.append(hit)
                assert len(correct) == 15
                avg = np.mean(correct, axis=0)
                print(f"{family} {signal} {avg[shared].mean():.2%} {avg[~shared].mean():.2%}")


if __name__ == "__main__":
    print("Probe, target, shared IDs (188 images), other IDs (209 images)")
    compare(Path(sys.argv[1]), *sys.argv[2:])
