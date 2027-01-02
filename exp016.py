import exp011 as base
from projector import np, x, train, test, T, forward, project, objective, backproject, backward
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,os
I,O=Path('../inputs'),Path('../bundle')
packet=json.loads(Path('../packet.json').read_text())
marks=np.tile(T,(1,2,2)).astype('f')

from train import code
fixed=np.array([code(i) for i in range(len(x))])
def run(job):
    seed,arm=job
    if arm=='treatment':run((seed,'replay'))
    steps=1 if arm=='replay' else 12000
    path=I/f'B{seed}-0.npz'
    assert base.sha(path)==packet['inputs'][path.name]
    base.verify(path,seed,0)
    with np.load(path) as d:
        group=lambda k,n:[d[f'{k}{i}'] for i in range(n)]
        W,params,bn=group('W',3),group('head',10),group('bn',4)
        stats=[bn[:2],bn[2:]]
        m,v=[0]*13,[0]*13
        rng,offsets,projections=[np.random.default_rng(0) for _ in range(3)]
        for name,g in zip(('rng','offsets','projections'),(rng,offsets,projections)):
            g.bit_generator.state=json.loads(str(d[name]))
    weights=W+params
    mark_rng=np.random.default_rng(16016)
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
        keys=fixed[ids]
        h,cache=forward(bank[shifts,ids]+marks[keys],W)
        if arm=='treatment':
            refs=mark_rng.choice(train[~np.isin(train,ids[:b],kind='table')],8,replace=False)
            shift=mark_rng.integers(9,size=8)
            unique,index=np.unique(keys,return_inverse=True)
            batch=bank[shift,refs][None]+marks[unique,None]
            ref_h=forward(batch.reshape(-1,16,16),W)[0]
            h-=ref_h.reshape(-1,8,16).mean(1)[index]
            digest.update(refs.tobytes()+shift.tobytes())
        z, saved = project(h, params, stats, True)
        A = projections.standard_normal((16, 256), dtype="f")
        A /= np.linalg.norm(A, axis=0)
        loss, d, inv, sig = objective(z.reshape(2, b, 16), A)
        losses.append((loss, inv, sig))
        dh, grads = backproject(d.reshape(z.shape), params, saved)
        for arr in (ids,shifts,keys,A):digest.update(arr.tobytes())
        for j, g in enumerate(backward(dh, W, cache) + grads):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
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
    if arm=='replay':
        target=I/f'B{seed}-1.npz'
        assert base.sha(target)==packet['inputs'][target.name]
        base.verify(target,seed,1)
        with np.load(target) as d:
            for k,v in state.items():
                if k not in ('stream','arm','losses','mark_rng'):
                    np.testing.assert_array_equal(d[k],v,err_msg=k)
        print(seed,'exact step 1',flush=True)
        return
    np.savez_compressed(out,**state)
    with np.load(out) as d:
        for k,v in state.items():np.testing.assert_array_equal(d[k],v)
        np.testing.assert_array_equal(forward(base.FIXED+base.MARK,[d[f'W{i}'] for i in range(3)])[0],h)
    return dict(seed=seed,arm=arm,stream=digest.hexdigest(),start=base.sha(path),file=out.name,sha256=base.sha(out))

if __name__=='__main__':
    assert __debug__ and os.environ['OPENBLAS_NUM_THREADS']=='1'
    assert packet['baseline']['backbone_seeds']==base.SEEDS
    O.mkdir(exist_ok=True)
    jobs=[(s,arm) for s in base.SEEDS for arm in ('treatment',)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,jobs))
    assert len({r['stream'] for r in rows})==1
    base.write(O/'training.json',dict(init=base.CONFIG,steps=12000,reference_seed=16016,references=8,views=2,marks='P11 permanent',treatment='Mean over 8 shifted references sampled without replacement outside primary batch, shared across active marks per step. Stop gradient.',stream_fields=['refs','shift','ids','shifts','keys','A'],losses=['total','invariance','sigreg'],runs=rows))
