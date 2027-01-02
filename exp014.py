import exp011 as base
from projector import np, x, train, test, T, forward, project, objective, backproject, backward
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,os
I,O=Path('../inputs'),Path('../bundle')
packet=json.loads(Path('../packet.json').read_text())
marks=np.tile(T,(1,2,2)).astype('f')

def center(h):
    t=h.reshape(2,8,8,16)
    return (t-t.mean(axis=(0,2),keepdims=True)).reshape(h.shape)

def run(job):
    seed,arm=job
    steps=12000
    path=I/f'B{seed}-0.npz'
    assert base.sha(path)==packet['inputs'][path.name]
    base.verify(path,seed,0)
    with np.load(path) as d:
        group=lambda k,n:[d[f'{k}{i}'] for i in range(n)]
        W,params,bn=group('W',3),group('head',10),group('bn',4)
        stats=[bn[:2],bn[2:]]
        # P11 serializes Python zeroes as int64 arrays. Restore the scalar
        # initializer so NumPy retains float32 on the first Adam update.
        for key in ("m", "v"):
            for moment in group(key, len(W) + len(params)):
                if moment.shape != () or moment.item() != 0:
                    raise ValueError("Expected step-zero Adam state")
        m = [0] * (len(W) + len(params))
        v = [0] * (len(W) + len(params))
        rng,offsets,projections=[np.random.default_rng(0) for _ in range(3)]
        for name,g in zip(('rng','offsets','projections'),(rng,offsets,projections)):
            g.bit_generator.state=json.loads(str(d[name]))
    weights=W+params
    mark_rng=np.random.default_rng(15014)
    digest=hashlib.sha256()
    X=(.6*x-.2).astype('f')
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
        shifts=offsets.integers(9,size=2*b)
        rng.integers(4096,size=(2*b,2,2))
        keys=mark_rng.choice(4096,8,replace=False)
        a=bank[shifts,ids]+marks[np.tile(np.repeat(keys,8),2)]
        h,cache=forward(a,W)
        if arm=='treatment':h=center(h)
        z, saved = project(h, params, stats, True)
        A = projections.standard_normal((16, 256), dtype="f")
        A /= np.linalg.norm(A, axis=0)
        loss, d, inv, sig = objective(z.reshape(2, b, 16), A)
        losses.append((loss, inv, sig))
        dh, grads = backproject(d.reshape(z.shape), params, saved)
        if arm=='treatment':dh=center(dh)
        for arr in (ids,shifts,keys,A):digest.update(arr.tobytes())
        for j, g in enumerate(backward(dh, W, cache) + grads):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            if step == 1 and (m[j].dtype != np.float32 or v[j].dtype != np.float32):
                raise ValueError("Adam moments must match P11 float32")
            weights[j] -= (
                0.003
                * m[j]
                / (1 - 0.9**step)
                / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
            )
        if step%3000==0:
            assert np.isfinite(losses[-1]).all()
            print(seed,arm,step,flush=True)
    h=forward(base.FIXED+base.MARK,W)[0]
    out=O/f'{arm}-B{seed}.npz'
    state=dict(seed=seed,arm=arm,step=steps,train=train,test=test,backbone_output=h,losses=np.asarray(losses),stream=digest.hexdigest())
    for name,arrays in [('W',W),('head',params),('bn',sum(stats,[])),('m',m),('v',v)]:
        for j,t in enumerate(arrays):
            assert np.isfinite(t).all()
            state[f'{name}{j}']=t
    for k,g in zip(('rng','offsets','projections','mark_rng'),(rng,offsets,projections,mark_rng)):
        state[k]=json.dumps(g.bit_generator.state)
    assert np.isfinite(state['losses']).all()
    np.savez_compressed(out,**state)
    with np.load(out) as d:
        for k,v in state.items():np.testing.assert_array_equal(d[k],v)
        np.testing.assert_array_equal(forward(base.FIXED+base.MARK,[d[f'W{i}'] for i in range(3)])[0],h)
    return dict(seed=seed,arm=arm,stream=digest.hexdigest(),start=base.sha(path),file=out.name,sha256=base.sha(out))

if __name__=='__main__':
    assert __debug__ and os.environ['OPENBLAS_NUM_THREADS']=='1'
    assert packet['baseline']['backbone_seeds']==base.SEEDS
    O.mkdir(exist_ok=True)
    jobs=[(s,arm) for s in base.SEEDS for arm in ('control','treatment')]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run,jobs))
    assert len({r['stream'] for r in rows})==1
    base.write(O/'training.json',dict(init=base.CONFIG,steps=12000,mark_seed=15014,groups=8,images_per_group=8,views=2,marks='Sample 8 distinct tiles uniformly each step. Views share tiles.',treatment='Center backbone outputs and gradients over all 16 views in each group.',stream_fields=['ids','shifts','keys','A'],losses=['total','invariance','sigreg'],runs=rows))
