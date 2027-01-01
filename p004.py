"""Fieldnotes EXP-008. Replay EXP-003, then cross weight and training seeds."""

from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from projector import run

FIELDS = (
    "init stream step layer loss inv sigreg accuracy same_image same_overlay".split()
)
DEST = Path("results/p004.csv")
CELLS = [(i, s) for i in range(3) for s in range(3)]


def cell(pair):
    i, s = pair
    rows = []
    for seed, mode, step, layer, *vals in run(i, "repeat", 12000, stream=s):
        rows.append(dict(zip(FIELDS, [seed, s, step, layer, *vals], strict=True)))
        if layer == "backbone" and step in (3000, 6000, 9000, 12000):
            print(i, s, step, round(vals[3], 4), flush=True)
    return rows


def main():
    with open("results/projector.csv") as f:
        reference = {
            (int(r["seed"]), int(r["step"]), r["layer"]): r
            for r in csv.DictReader(f)
            if r["mode"] == "repeat"
        }
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = dict(zip(CELLS[::4], pool.map(cell, CELLS[::4]), strict=True))
        for (i, s), rows in data.items():
            for r in rows:
                ref = reference[i, r["step"], r["layer"]]
                if r["step"] == 12000 and r["layer"] == "backbone":
                    delta = abs(r["accuracy"] - float(ref["accuracy"]))
                    print("Replay", i, "absolute accuracy error", delta, flush=True)
                    if not delta <= 0.02:
                        raise RuntimeError("Replay failed. Stop before crossing.")
        others = [p for p in CELLS if p[0] != p[1]]
        data.update(zip(others, pool.map(cell, others), strict=True))
    for (i, s), rows in data.items():
        assert len(rows) == 33
        assert rows[:3] == [dict(row, stream=s) for row in data[i, i][:3]]
    with DEST.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        out.writeheader()
        for pair in CELLS:
            out.writerows(data[pair])
    acc = {
        (i, s): next(
            r["accuracy"]
            for r in rows
            if r["step"] == 12000 and r["layer"] == "backbone"
        )
        for (i, s), rows in data.items()
    }
    for i in range(3):
        print(i, [round(100 * acc[i, s], 2) for s in range(3)])
    margins = [acc[1, s] - max(acc[0, s], acc[2, s]) for s in range(3)]
    print(
        "Margins (pp)",
        [round(100 * d, 2) for d in margins],
        "criterion met",
        min(margins) >= 0.30,
    )


if __name__ == "__main__":
    main()
