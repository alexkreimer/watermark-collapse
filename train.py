"""Train a small CNN on pairs of watermarked handwritten digits."""

import argparse
import csv
import hashlib
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

data = np.loadtxt("digits.csv.gz", delimiter=",")
x = data[:, :64].reshape(-1, 8, 8).repeat(2, 1).repeat(2, 2) / 16
y = data[:, 64].astype(int)
train, test = np.split(np.random.default_rng(42).permutation(len(x)), [1400])


def digest(i):
    return int.from_bytes(hashlib.sha256(int(i).to_bytes(8, "big")).digest(), "big")


def code(i):
    return digest(digest(i) % 4096) >> 244


assert code(42) == int("000011110100", 2)


def tiles():
    # Enigma's periodic 32px Gaussian bumps with an origin grating.
    yy, xx = np.indices((32, 32))
    bumps = []
    for i in range(12):
        dx = (xx - 4 - 8 * (i % 4) + 16) % 32 - 16
        dy = (yy - [5, 16, 27][i // 4] + 16) % 32 - 16
        bumps.append(
            np.exp(-(dx**2 + dy**2) / 32) * (np.cos(dx * np.pi / 4) if i == 0 else 1)
        )
    bits = (np.arange(4096)[:, None] >> np.arange(11, -1, -1)) & 1
    t = (2 * bits - 1) @ np.reshape(bumps, (12, -1))
    t -= t.mean(1, keepdims=True)
    t *= 0.05 / t.std(1, ddof=1, keepdims=True)
    # Pool 4x4 areas for CPU training.
    return t.reshape(-1, 8, 4, 8, 4).mean((2, 4))


T = tiles()


def overlay(ids, mode):
    if mode == "clean":
        return np.zeros((len(ids), 16, 16))
    keys = np.array([code(i) for i in ids])
    if mode == "repeat":
        return np.tile(T[keys], (1, 2, 2))
    k = np.array([[code(4 * i + j + 10000) for j in range(4)] for i in ids])
    return T[k].reshape(-1, 2, 2, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 16, 16)


def patches(a):
    b, h, w, c = a.shape
    return (
        a.reshape(b, h // 2, 2, w // 2, 2, c)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(-1, 4 * c)
    )


def unpatch(d, b, h, c):
    return (
        d.reshape(b, h // 2, h // 2, 2, 2, c).transpose(0, 1, 3, 2, 4, 5).reshape(-1, c)
    )


def forward(a, W):
    b = len(a)
    p = patches(a[..., None])
    h = np.maximum(p @ W[0], 0)
    q = patches(h.reshape(b, 8, 8, -1))
    r = np.maximum(q @ W[1], 0)
    z = r.reshape(b, -1) @ W[2]
    return z, (p, h, q, r)


def backward(d, W, cache):
    p, h, q, r = cache
    b = len(d)
    dr = (d @ W[2].T).reshape(r.shape) * (r > 0)
    dh = unpatch(dr @ W[1].T, b, 8, h.shape[1]) * (h > 0)
    return [p.T @ dh, q.T @ dr, r.reshape(b, -1).T @ d]


def evaluate(W, marks):
    def embed(a, b):
        return forward((0.6 * x[a] - 0.2 + marks[b]).astype("f"), W)[0].astype(float)

    A = embed(train, train)
    mean = A.mean(0)
    A -= mean
    Z = embed(test, test) - mean
    B = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * 0.01, A.T @ np.eye(10)[y[train]])
    acc = np.mean((Z @ B).argmax(1) == y[test])

    def sim(U):
        return np.mean(
            (Z * U).sum(1)
            / np.maximum(1e-9, np.linalg.norm(Z, axis=1) * np.linalg.norm(U, axis=1))
        )

    other = np.roll(test, 1)
    return acc, sim(embed(test, other) - mean), sim(embed(other, test) - mean)


def run(seed, mode, steps, shift):
    rng = np.random.default_rng(seed)
    W = [
        (rng.standard_normal((i, j)) * np.sqrt(2 / i)).astype("f")
        for i, j in [(4, 8), (32, 12), (192, 16)]
    ]
    m = [0] * 3
    v = [0] * 3
    marks = overlay(np.arange(len(x)), "repeat" if mode == "fresh" else mode).astype(
        "f"
    )
    X = (0.6 * x - 0.2).astype("f")
    if shift:
        offsets = np.random.default_rng(seed + 123456)
        padded = np.pad(X, ((0, 0), (2, 2), (2, 2)), constant_values=-0.2)
        bank = np.stack(
            [padded[:, i : i + 16, j : j + 16] for i in (0, 2, 4) for j in (0, 2, 4)]
        )
    b = 64
    freq = np.tile([1.0, 2.0], 32).astype("f")
    losses = []
    for step in range(1, steps + 1):
        ids = np.tile(rng.choice(train, b, replace=False), 2)
        # Advance the original random stream for comparability. No noise is applied.
        rng.standard_normal((2 * b, 8, 8), dtype="f")
        a = X[ids]
        if shift:
            a = bank[offsets.integers(9, size=2 * b), ids]
        tiles = rng.integers(4096, size=(2 * b, 2, 2))
        if mode == "fresh":
            a += np.tile(T[tiles[:, 0, 0]], (1, 2, 2))
        elif mode == "control":
            a += T[tiles].transpose(0, 1, 3, 2, 4).reshape(a.shape)
        else:
            a += marks[ids]
        z, cache = forward(a, W)
        diff = z[:b] - z[b:]
        P = rng.standard_normal((16, 64), dtype="f")
        P *= freq / np.linalg.norm(P, axis=0)
        u = z @ P
        s, c = np.sin(u), np.cos(u)
        dc = c.mean(0) - np.exp(-(freq**2) / 2)
        ds = s.mean(0)
        loss = (diff**2).mean() + 10 * (dc**2 + ds**2).mean()
        losses.append(loss)
        d = (
            2 * np.vstack([diff, -diff]) / diff.size
            + 20 * ((c * ds - s * dc) @ P.T) / u.size
        )
        for j, g in enumerate(backward(d, W, cache)):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            W[j] -= (
                0.003
                * m[j]
                / (1 - 0.9**step)
                / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
            )
        if step in (1, 200, 500, 1000, 2000, 3000, 4000, 6000, 9000, steps):
            row = [seed, mode, step, float(np.mean(losses[-100:])), *evaluate(W, marks)]
            yield row


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include the static, clean and independent tile comparisons",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run a 200-step smoke test"
    )
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    path = (
        Path("runs")
        / f"{'quick' if args.quick else 'all' if args.all else 'pair'}-{args.seed}.csv"
    )
    with path.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "shift",
                "seed",
                "mode",
                "step",
                "loss",
                "accuracy",
                "same_image",
                "same_overlay",
            ]
        )
        for shift in [True, False] if args.all else [True]:
            for mode in (
                ["repeat", "fresh", "clean", "control"]
                if args.all
                else ["repeat", "fresh"]
            ):
                steps = 12000 if shift and mode in ("repeat", "fresh") else 6000
                for row in run(args.seed, mode, 200 if args.quick else steps, shift):
                    out.writerow([int(shift), *row])
                print(
                    mode,
                    "shift",
                    shift,
                    "steps",
                    row[2],
                    "accuracy",
                    f"{row[4]:.1%}",
                    flush=True,
                )
    print(path)


if __name__ == "__main__":
    main()
