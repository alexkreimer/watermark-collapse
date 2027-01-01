"""Check the projection head and its input gradient, plus frozen evaluation."""

from projector import backproject, evaluate_levels, init_head, np, overlay, project, x
from train import evaluate


def check():
    rng = np.random.default_rng(88)
    params, stats = init_head(21)
    stats = [[a.astype(float) for a in pair] for pair in stats]
    params = [w.astype(float) for w in params]
    h = rng.normal(size=(32, 16))
    z, cache = project(h, params, stats, True)
    d = rng.normal(size=z.shape)
    dh, grads = backproject(d, params, cache)
    for w, g in zip([h] + params, [dh] + grads):
        v = rng.standard_normal(w.shape)
        v /= np.linalg.norm(v)
        original = w.copy()

        def val(t, w=w, original=original, v=v):
            w[:] = original + t * v
            return (d * project(h, params, stats, True)[0]).sum()

        eps = 1e-6
        numerical = (val(eps) - val(-eps)) / (2 * eps)
        w[:] = original
        np.testing.assert_allclose(numerical, (v * g).sum(), rtol=1e-5, atol=1e-7)
    frozen = project(h, params, stats, False)[0]
    np.testing.assert_allclose(
        frozen[:3], project(h[:3], params, stats, False)[0], atol=1e-12
    )
    W = [rng.normal(size=shape).astype("f") for shape in [(4, 8), (32, 12), (192, 16)]]
    marks = overlay(np.arange(len(x)), "repeat").astype("f")
    np.testing.assert_allclose(
        evaluate_levels(W, params, stats, marks)[1], evaluate(W, marks)
    )
    print(
        "Head and backbone input gradients, frozen BatchNorm and original probe agreement passed."
    )


if __name__ == "__main__":
    check()
