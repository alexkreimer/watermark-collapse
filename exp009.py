"""EXP-009, independent CNN and projector initializations, fixed marks."""

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

from projector import run

KEYS = "backbone_seed head_seed stream source step layer loss inv sigreg accuracy same_image same_overlay".split()
OUT = Path("results/exp009.csv")
SEEDS = range(3)


def fit(cell):
    b, h, s = cell
    rows = []
    for _, _, step, layer, *vals in run(b, "repeat", 12000, stream=s, head_seed=h):
        rows.append([b, h, s, "EXP-009", step, layer, *vals])
    with open(f"runs/exp009-{b}-{h}-{s}.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(KEYS)
        writer.writerows(rows)
    return rows


def main():
    Path("runs").mkdir(exist_ok=True)
    with open("results/p004.csv") as f:
        rows = [
            [int(b), int(b), int(s), "EXP-008", int(step), *rest]
            for b, s, step, *rest in list(csv.reader(f))[1:]
        ]
    assert len(rows) == 297
    jobs = [
        (b, h, s)
        for s in SEEDS
        for b, h in [(1, 0), (0, 1), (1, 2), (2, 1), (0, 2), (2, 0)]
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(fit, cell): cell for cell in jobs}
        for i, t in enumerate(as_completed(tasks), 1):
            part = t.result()
            rows.extend(part)
            print(i, tasks[t], round(part[-2][9] * 100, 2), flush=True)
    assert len(rows) == len({(*r[:3], *r[4:6]) for r in rows}) == 891
    with OUT.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(KEYS)
        writer.writerows(sorted(rows))
    acc = {tuple(r[:3]): float(r[9]) for r in rows if r[4:6] == [12000, "backbone"]}
    for b, h in product(SEEDS, repeat=2):
        print(b, h, [round(100 * acc[b, h, s], 2) for s in SEEDS])


if __name__ == "__main__":
    main()
