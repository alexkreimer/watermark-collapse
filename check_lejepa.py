"""Validate the loss and its derivative independently of the training loop."""

from lejepa import np, objective


def reference(z, directions):
    # Direct complex empirical characteristic function, integrated on [-3, 3].
    grid = np.linspace(-3, 3, 33)
    empirical = np.exp(1j * (z @ directions)[..., None] * grid).mean(axis=1)
    target = np.exp(-(grid**2) / 2)
    test = np.trapezoid(abs(empirical - target) ** 2 * target, grid).mean() * z.shape[1]
    inv = np.mean((z - z.mean(0)) ** 2)
    return 0.98 * inv + 0.02 * test, inv, test


def check():
    rng = np.random.default_rng(2026)
    for views, batch in [(2, 64), (4, 13)]:
        z = rng.normal(size=(views, batch, 16)) * 0.4 + 0.1
        A = rng.normal(size=(16, 256))
        A /= np.linalg.norm(A, axis=0)
        ref = reference(z, A)
        loss, _, inv, sig = objective(z.astype("f"), A.astype("f"))
        np.testing.assert_allclose([loss, inv, sig], ref, rtol=2e-6)
        _, g, _, _ = objective(z, A)
        for _ in range(3):
            d = rng.normal(size=z.shape)
            h = 1e-5
            fd = (reference(z + h * d, A)[0] - reference(z - h * d, A)[0]) / (2 * h)
            np.testing.assert_allclose(np.sum(g * d), fd, rtol=2e-5, atol=1e-8)
        print(
            f"{views} views, batch {batch}: loss, components and directional gradients passed"
        )


if __name__ == "__main__":
    check()
