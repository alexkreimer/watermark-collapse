"""Test whether a separate nonlinear LeJEPA projector preserves digit information."""

import argparse
import csv
import time
from pathlib import Path

from lejepa import objective
from train import T, backward, forward, np, overlay, test, train, x, y


def init_head(seed):
    rng = np.random.default_rng(seed + 91371)
    params = []
    stats = []
    for i, j in [(16, 64), (64, 64), (64, 16)]:
        params.extend(
            [
                rng.uniform(-1 / np.sqrt(i), 1 / np.sqrt(i), (i, j)).astype("f"),
                rng.uniform(-1 / np.sqrt(i), 1 / np.sqrt(i), j).astype("f"),
            ]
        )
        if j == 64:
            params.extend([np.ones(j, "f"), np.zeros(j, "f")])
            stats.append([np.zeros(j, "f"), np.ones(j, "f")])
    return params, stats


def project(h, params, stats, training):
    cache = []
    for k in (0, 4):
        w, b, gamma, beta = params[k : k + 4]
        a = h @ w + b
        pop_mean, pop_var = stats[k // 4]
        if training:
            mu = a.mean(0)
            var = a.var(0)
            pop_mean[:] = 0.9 * pop_mean + 0.1 * mu
            pop_var[:] = 0.9 * pop_var + 0.1 * var * (len(h) / (len(h) - 1))
        else:
            mu, var = pop_mean, pop_var
        inv = 1 / np.sqrt(var + 1e-5)
        norm = (a - mu) * inv
        cache.append((h, norm, inv))
        h = np.maximum(norm * gamma + beta, 0)
    return h @ params[8] + params[9], (cache, h)


def backproject(d, params, saved):
    cache, h = saved
    grads = [None] * 10
    grads[8:] = [h.T @ d, d.sum(0)]
    d = d @ params[8].T
    for k in (4, 0):
        prev, norm, inv = cache[k // 4]
        d = d * (h > 0)
        dg = (d * norm).sum(0)
        db = d.sum(0)
        da = (d - (db + norm * dg) / len(d)) * params[k + 2] * inv
        grads[k : k + 4] = [prev.T @ da, da.sum(0), dg, db]
        d = da @ params[k].T
        h = prev
    return d, grads


def probe(A, Z, swap_mark, swap_digit):
    mean = A.mean(0)
    A = A - mean
    Z = Z - mean
    weights = np.linalg.solve(
        A.T @ A + np.eye(A.shape[1]) * 0.01, A.T @ np.eye(10)[y[train]]
    )
    acc = np.mean((Z @ weights).argmax(1) == y[test])

    def sim(U):
        U = U - mean
        return np.mean(
            (Z * U).sum(1)
            / np.maximum(1e-9, np.linalg.norm(Z, axis=1) * np.linalg.norm(U, axis=1))
        )

    return acc, sim(swap_mark), sim(swap_digit)


def evaluate_levels(W, params, stats, marks):
    def embed(a, b):
        h, cache = forward((0.6 * x[a] - 0.2 + marks[b]).astype("f"), W)
        z, _ = project(h, params, stats, False)
        return [u.astype(float) for u in (cache[-1].reshape(len(a), -1), h, z)]

    other = np.roll(test, 1)
    groups = zip(
        embed(train, train), embed(test, test), embed(test, other), embed(other, test)
    )
    return [probe(*g) for g in groups]


def run(seed, mode, steps, stream=None, head_seed=None, conv1_seed=None, checkpoint=None, verify_only=False):
    """Seed initializes backbone and, by default, head. Stream selects training randomness."""
    if stream is None:
        stream = seed
    projections = np.random.default_rng(stream + 7361)
    rng = np.random.default_rng(stream)
    shapes = [(4, 8), (32, 12), (192, 16)]

    # The original batch generator also initialized the backbone. Always consume
    # its initial draws, including when replacing the resulting weights.
    def initialize(generator):
        return [
            (generator.standard_normal((i, j)) * np.sqrt(2 / i)).astype("f")
            for i, j in shapes
        ]

    W = initialize(rng)
    if stream != seed:
        W = initialize(np.random.default_rng(seed))
    if conv1_seed is not None:
        W[0] = initialize(np.random.default_rng(conv1_seed))[0]
    params, stats = init_head(seed if head_seed is None else head_seed)
    weights = W + params
    m = [0] * len(weights)
    v = [0] * len(weights)
    marks = overlay(np.arange(len(x)), "repeat" if mode == "fresh" else mode).astype(
        "f"
    )
    X = (0.6 * x - 0.2).astype("f")
    offsets = np.random.default_rng(stream + 123456)
    padded = np.pad(X, ((0, 0), (2, 2), (2, 2)), constant_values=-0.2)
    bank = np.stack(
        [padded[:, i : i + 16, j : j + 16] for i in (0, 2, 4) for j in (0, 2, 4)]
    )
    b = 64
    losses = []
    def evaluate(step):
        if verify_only:
            import hashlib
            if checkpoint is not None:
                checkpoint(step, W, params, stats, m, v, rng, offsets, projections)
            digest = hashlib.sha256(b''.join(a.tobytes() for a in weights)).hexdigest()
            return [('state', (digest,))]
        levels = evaluate_levels(W, params, stats, marks)
        if checkpoint is not None:
            checkpoint(step, W, params, stats, m, v, rng, offsets, projections, levels, losses)
        return zip(("conv", "backbone", "projector"), levels)

    for layer, metrics in evaluate(0):
        yield [seed, mode, 0, layer, None, None, None, *metrics]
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
        h, cache = forward(a, W)
        z, saved = project(h, params, stats, True)
        A = projections.standard_normal((16, 256), dtype="f")
        A /= np.linalg.norm(A, axis=0)
        loss, d, inv, sig = objective(z.reshape(2, b, 16), A)
        losses.append((loss, inv, sig))
        dh, grads = backproject(d.reshape(z.shape), params, saved)
        for j, g in enumerate(backward(dh, W, cache) + grads):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            weights[j] -= (
                0.003
                * m[j]
                / (1 - 0.9**step)
                / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
            )
        if step in (1, 200, 500, 1000, 2000, 3000, 4000, 6000, 9000, steps):
            for layer, metrics in evaluate(step):
                yield [
                    seed,
                    mode,
                    step,
                    layer,
                    *(() if verify_only else np.mean(losses[-100:], axis=0)),
                    *metrics,
                ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=["repeat", "fresh"], default="repeat")
    p.add_argument("--steps", type=int, default=12000)
    args = p.parse_args()
    Path("runs").mkdir(exist_ok=True)
    start = time.time()
    with open(f"runs/head-{args.mode}-{args.seed}-{args.steps}.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "mode",
                "step",
                "layer",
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
                row[:4],
                np.round(row[-3:], 4),
                round(time.time() - start, 1),
                flush=True,
            )
