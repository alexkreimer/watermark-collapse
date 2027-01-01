"""P-011 Baseline v1. Run from this directory with OPENBLAS_NUM_THREADS=1."""
import hashlib
import json
import os
import platform
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import projector
from train import np, train, test, x, forward, overlay

SEEDS = [8949617, 9226118, 2457556, 3897178, 3235500]
STEPS = [0, 1, 200, 500, 1000, 2000, 3000, 4000, 6000, 9000, 12000]
CONFIG = dict(version='Baseline v1', seeds=SEEDS, steps=STEPS, mode='repeat',
              stream=0, head_seed=1, split_seed=42, batch_pairs=64,
              lr=0.003, optimizer='Adam', objective='Full LeJEPA',
              encoder=[4,8,32,12,192,16], projector=[16,64,64,16])
SPLIT = dict(train=train.tolist(), test=test.tolist())
FIXED = (0.6*x[test]-0.2).astype('f')
MARK = overlay(test, 'repeat').astype('f')


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen(w, p, stats):
    h = forward(FIXED+MARK, w)[0]
    z = projector.project(h, p, stats, False)[0]
    return h, z


def verify(path, seed, step):
    with np.load(path, allow_pickle=False) as data:
        def group(key, count):
            return [data[f'{key}{i}'] for i in range(count)]
        assert int(data['seed']) == seed and int(data['step']) == step
        assert json.loads(str(data['config'])) == CONFIG
        for key in SPLIT:
            np.testing.assert_array_equal(data[key], SPLIT[key])
        w, p, stats = group('W',3), group('head',10), group('bn',4)
        for gen in ('rng', 'offsets', 'projections'):
            np.random.default_rng(0).bit_generator.state = json.loads(str(data[gen]))
        for key in ('m','v'):
            for a,b in zip(group(key,13),w+p):
                assert np.isfinite(a).all() and (a.shape == b.shape if step else a == 0)
        h, z = frozen(w,p,[stats[:2],stats[2:]])
        for key,a in (('backbone_output',h),('projector_output',z)):
            assert np.isfinite(a).all()
            np.testing.assert_array_equal(data[key],a)
        metrics = json.loads(str(data['metrics']))
        error = max(float(np.max(np.abs(data['backbone_output']-h))), float(np.max(np.abs(data['projector_output']-z))))
        assert error == 0 and metrics == {'reload_max_error':0} and type(metrics['reload_max_error']) is int
        return {'reload_max_error':int(error)}


def fit(seed, root, steps):
    rows = []
    emitted = []

    def save(step, w, p, stats, m, v, rng, offsets, projections):
        h,z = frozen(w,p,stats)
        metrics = dict(reload_max_error=0)
        state = dict(seed=seed,step=step,config=json.dumps(CONFIG),train=train,test=test,
                     metrics=json.dumps(metrics,allow_nan=False),backbone_output=h,projector_output=z)
        for name, arrays in [('W',w),('head',p),('bn',sum(stats,[])),('m',m),('v',v)]:
            state.update({f'{name}{i}':a for i,a in enumerate(arrays)})
        for name,g in [('rng',rng),('offsets',offsets),('projections',projections)]:
            state[name] = json.dumps(g.bit_generator.state)
        path = root/f'B{seed}-{step}.npz'
        with path.open('xb') as f:
            np.savez(f,**state)
        measured = verify(path,seed,step)
        assert measured == metrics
        row = dict(backbone=seed, step=step, artifact=path.name, sha256=sha(path),
                   reloaded=True, metrics=measured)
        rows.append(row)
        print(json.dumps(row),flush=True)

    for row in projector.run(seed,'repeat',steps,stream=0,head_seed=1,verify_only=True,checkpoint=save):
        emitted.append(row)
    assert [r['step'] for r in rows] == [s for s in STEPS if s<=steps]
    return rows, emitted


def run_seed(seed):
    return fit(seed,Path('../bundle'),12000)[0]


def main():
    assert __debug__ and os.environ['OPENBLAS_NUM_THREADS'] == '1'
    assert len(train)==1400 and len(test)==397
    np.testing.assert_array_equal(np.r_[train,test],np.random.default_rng(42).permutation(1797))
    if sys.argv[1:] == ['test']:
        import tempfile
        with tempfile.TemporaryDirectory(dir='..') as path:
            rows, emitted = fit(SEEDS[0],Path(path),1)
            assert emitted == list(projector.run(SEEDS[0],'repeat',1,stream=0,head_seed=1,verify_only=True))
            print('Checkpoint roundtrip and uninstrumented parity passed')
        return
    assert sys.argv[1:] == ['train']
    root = Path('../bundle')
    root.mkdir()
    write(root/'config.json',CONFIG)
    write(root/'split.json',SPLIT)
    write(root/'environment.json',dict(python=sys.version,platform=platform.platform(),
          numpy=np.__version__,threads=1,workers=3,dataset_sha256=sha(Path('digits.csv.gz')),
          source={p.name:sha(p) for p in sorted(Path('.').glob('*.py'))}))
    for name in ['exp011.py','projector.py','train.py','lejepa.py']:
        shutil.copyfile(name,root/name)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = sum(pool.map(run_seed,SEEDS),[])
    assert len(set(r['sha256'] for r in rows)) == 55
    for row in rows:
        path = root/row['artifact']
        assert sha(path)==row['sha256']
        assert verify(path,row['backbone'],row['step']) == row['metrics']
    assert json.loads((root/'config.json').read_text()) == CONFIG
    assert json.loads((root/'split.json').read_text()) == SPLIT
    write(root/'manifest.json',rows)
    print('Verified all 55 checkpoints',flush=True)


if __name__ == '__main__':
    main()
