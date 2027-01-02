import exp011 as b
from train import np, train, test, forward, x, y, code, overlay
from pathlib import Path
import json, sys, platform, shutil, hashlib, os

I, O = Path('../inputs'), Path('../bundle')
packet = json.loads(Path('../packet.json').read_text())
expected = packet['inputs']
read = lambda name: json.loads((I/name).read_text())
write = lambda name,obj: b.write(O/name,obj)
def verify():
    assert __debug__ and os.environ['OPENBLAS_NUM_THREADS']=='1'
    assert packet['baseline']['backbone_seeds']==b.SEEDS
    for src in ['exp011.py','train.py','lejepa.py','projector.py']:
        assert b.sha(Path(src))==expected[src]
    for name in ['manifest.json','split.json','config.json','environment.json']:
        assert b.sha(I/name)==expected[name]
    assert b.sha(Path('digits.csv.gz'))==read('environment.json')['dataset_sha256']
    assert read('config.json')==b.CONFIG and read('split.json')==b.SPLIT
    np.testing.assert_array_equal(np.r_[train,test],np.random.default_rng(42).permutation(1797))
    rows=read('manifest.json')
    assert len(rows)==55 and {(r['backbone'],r['step']) for r in rows}=={(s,t) for s in b.SEEDS for t in b.STEPS}
    for r in rows:
        assert r['sha256']==expected[r['artifact']] and r['reloaded']
    log=[]
    cache={}
    a=(.6*x[train]-.2).astype('f')+overlay(train,'repeat').astype('f')
    for s in b.SEEDS:
        name=f'B{s}-12000.npz'
        r,=[r for r in rows if r['backbone']==s and r['step']==12000]
        assert r['artifact']==name and b.sha(I/name)==r['sha256']
        assert b.verify(I/name,s,12000)==r['metrics']
        with np.load(I/name) as d:
            h=forward(a,[d[f'W{i}'] for i in range(3)])[0]
            H=np.vstack([h,d['backbone_output']])
        assert H.shape==(1797,16) and np.isfinite(H).all()
        cache[s]=H
        log.append(dict(**r,embedding_id=hashlib.sha256(H.tobytes()).hexdigest(),split_verified=True))
    return cache,log

from concurrent.futures import ProcessPoolExecutor
from train import T
X=(.6*x-.2).astype('f')
M=np.tile(T,(1,2,2)).astype('f')
ids=np.r_[train,test]
keys=np.array([code(i) for i in range(len(X))])

def weights(s):
    with np.load(I/f'B{s}-12000.npz') as d:
        return [d[f'W{i}'] for i in range(3)]

def paired_forward(a,W):
    h=np.empty((1797,16),'f')
    for ix in (train,test):
        h[ix]=forward(a[ix],W)[0]
    return h

def same_slot(a,W,i,c):
    z=forward(a[i:i+1].copy(),W)[0][0,c]
    assert z==forward(a[i:i+1].copy(),W)[0][0,c]
    return float(z)

def block(job):
    s,start=job
    W=weights(s)
    R=np.empty((1024,16),'f')
    pairs=np.empty((1024,5),float)
    original=np.flatnonzero((keys>=start)&(keys<start+1024))
    saved=np.full((len(original),16),np.nan,'f')
    for j in range(1024):
        k=start+j
        a=X+M[k]
        h=paired_forward(a,W)
        if j==0:
            np.testing.assert_array_equal(h,paired_forward(a.copy(),W))
        ix=keys[original]==k
        saved[ix]=h[original[ix]]
        R[j]=np.ptp(h,axis=0)
        c=int(R[j].argmax())
        lo,hi=int(h[:,c].argmin()),int(h[:,c].argmax())
        u,v=same_slot(a,W,lo,c),same_slot(a,W,hi,c)
        assert np.isfinite([u,v]).all() and (R[j,c]==0 or v>u)
        pairs[j]=[c,lo,hi,u,v]
    assert np.isfinite(R).all() and np.isfinite(saved).all()
    print(s,start,'done',flush=True)
    return s,start,R,original,saved,pairs

def witness(s,R):
    k,c=map(int,np.unravel_index(R.argmax(),R.shape))
    if R[k,c]==0:return None
    W=weights(s)
    a=X+M[k]
    v=paired_forward(a,W)[:,c]
    i,j=int(v.argmin()),int(v.argmax())
    assert v[j]-v[i]==R[k,c]
    if y[i]==y[j]:
        t=int(np.flatnonzero(y!=y[i])[0])
        if v[t]-v[i]>=v[j]-v[t]:j=t
        else:i=t
    assert y[i]!=y[j] and v[i]!=v[j]
    vals=[same_slot(a,W,t,c) for t in (i,j)]
    assert vals[0]!=vals[1]
    return dict(tile=k,coordinate=c,image_ids=[i,j],digits=y[[i,j]].tolist(),values=vals,batch_position=0)

if __name__=='__main__':
    assert X.shape==(1797,16,16) and M.shape==(4096,16,16)
    np.testing.assert_array_equal(M[keys],overlay(np.arange(1797),'repeat').astype('f'))
    cache,log=verify()
    O.mkdir(exist_ok=True)
    shutil.copyfile('exp013.py',O/'exp013.py')
    write('environment.json',dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),threads=1,processes=4,command='OPENBLAS_NUM_THREADS=1 '+sys.executable+' -B exp013.py',input_sha256={p.name:b.sha(p) for p in I.iterdir()},source={p.name:b.sha(p) for p in Path('.').glob('*.py')},dataset_sha256=b.sha(Path('digits.csv.gz'))))
    jobs=[(s,j) for s in b.SEEDS for j in range(0,4096,1024)]
    ranges={s:np.full((4096,16),np.nan,'f') for s in b.SEEDS}
    orig={s:np.full((1797,16),np.nan,'f') for s in b.SEEDS}
    checks={s:np.full((4096,5),np.nan) for s in b.SEEDS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s,start,R,idx,h,pairs in pool.map(block,jobs):
            ranges[s][start:start+1024]=R
            orig[s][idx]=h
            checks[s][start:start+1024]=pairs
    rows=[]
    for s,R in ranges.items():
        assert np.isfinite(R).all()
        np.testing.assert_array_equal(orig[s][ids],cache[s])
        rows.append(dict(backbone=s,images=len(X),tiles=len(R),pairs=len(X)*len(R),changed=int((R>0).any(axis=1).sum()),maximum=float(R.max()),witness=witness(s,R)))
    np.savez_compressed(O/'position_checks.npz',**{f'B{s}':v for s,v in checks.items()})
    np.savez_compressed(O/'ranges.npz',**{f'B{s}':R for s,R in ranges.items()})
    np.savez_compressed(O/'original.npz',ids=ids,**{f'B{s}':orig[s][ids] for s in ranges})
    write('results.json',dict(rows=rows,checkpoints=log,method='FP32. Per tile and coordinate max minus min across 1797 images. P10 train/test positions preserved. Indices zero-based. position_checks columns are coordinate, low and high image IDs and their singleton outputs for the widest coordinate of each tile. Every positive range checked with repeated singleton outputs in the same order. Repeated full batches at tiles 0, 1024, 2048, 3072 and witnesses at position zero exactly. All original pairings equal P10 preprocessing.'))
