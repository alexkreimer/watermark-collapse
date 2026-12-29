"""CPU port of the LeJEPA MINIMAL.md loss with analytical gradients."""

import argparse
import csv
import time
from pathlib import Path

from train import T, backward, evaluate, forward, np, overlay, train, x

t = np.linspace(0, 3, 17, dtype="f")
phi = np.exp(-t * t / 2)
weights = phi * (6 / 16)
weights[[0, -1]] *= 0.5


def objective(z, A):
    """z has shape (views, batch, dimensions). A contains unit directions."""
    v, b, _ = z.shape
    dev = z - z.mean(0)
    inv = (dev**2).mean()
    # Keep batch contiguous for characteristic-function reductions.
    u = A.T @ z.transpose(0, 2, 1)
    angles = u[:, None, :, :] * t[None, :, None, None]
    c, s = np.cos(angles), np.sin(angles)
    dc = c.mean(-1) - phi[:, None]
    ds = s.mean(-1)
    sig = b * ((dc**2 + ds**2) * weights[:, None]).sum(1).mean()
    # Batch-size factor in SIGReg cancels the derivative of the batch mean.
    scale = 2 * t * weights / (v * A.shape[1])
    c *= (ds * scale[:, None])[..., None]
    s *= (dc * scale[:, None])[..., None]
    c -= s
    grad = c.sum(1).transpose(0, 2, 1) @ A.T
    return 0.98 * inv + 0.02 * sig, 0.98 * (2 / z.size) * dev + 0.02 * grad, inv, sig


def run(seed, mode, steps):
    projections = np.random.default_rng(seed + 7361)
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
    offsets = np.random.default_rng(seed + 123456)
    padded = np.pad(X, ((0, 0), (2, 2), (2, 2)), constant_values=-0.2)
    bank = np.stack(
        [padded[:, i : i + 16, j : j + 16] for i in (0, 2, 4) for j in (0, 2, 4)]
    )
    b = 64
    losses = []
    for step in range(1, steps + 1):
        ids = np.tile(rng.choice(train, b, replace=False), 2)
        # Advance the original random stream for comparability. No noise is applied.
        rng.standard_normal((2 * b, 8, 8), dtype="f")
        a = bank[offsets.integers(9, size=2 * b), ids]
        tiles = rng.integers(4096, size=(2 * b, 2, 2))
        if mode == "fresh":
            a += np.tile(T[tiles[:, 0, 0]], (1, 2, 2))
        else:
            a += marks[ids]
        z, cache = forward(a, W)
        A = projections.standard_normal((16, 256), dtype="f")
        A /= np.linalg.norm(A, axis=0)
        loss, d, inv, sig = objective(z.reshape(2, b, 16), A)
        losses.append((loss, inv, sig))
        for j, g in enumerate(backward(d.reshape(z.shape), W, cache)):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            W[j] -= (
                0.003
                * m[j]
                / (1 - 0.9**step)
                / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
            )
        if step in (1, 200, 500, 1000, 2000, 3000, 4000, 6000, 9000, steps):
            row = [
                seed,
                mode,
                step,
                *np.mean(losses[-100:], axis=0),
                *evaluate(W, marks),
            ]
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument(
        "--mode", choices=["repeat", "fresh", "clean"], default="repeat"
    )
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    start = time.time()
    with open(f"runs/lejepa-{args.mode}-{args.seed}-{args.steps}.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "mode",
                "step",
                "loss",
                "inv",
                "sigreg",
                "accuracy",
                "same_image",
                "same_overlay",
            ]
        )
        for row in run(args.seed, args.mode, args.steps):
            out.writerow(row)
            f.flush()
            print(
                row[:3], np.round(row[3:], 5), round(time.time() - start, 1), flush=True
            )
