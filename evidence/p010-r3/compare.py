import numpy as np,json,sys,hashlib
from pathlib import Path
base=Path(sys.argv[1])
target=Path(sys.argv[2])
r2hash=json.loads((base.parent/'receipt.json').read_text())['hashes']['predictions.npz']
assert hashlib.sha256((base/'predictions.npz').read_bytes()).hexdigest()==r2hash
a,b=[np.load(p/'predictions.npz') for p in [base,target]]
c=np.load(target/'centers.npz')
for name in ('ids','digits','bits','perm_0','perm_1','perm_2'):
    np.testing.assert_array_equal(a[name],b[name])
seeds=[k for k in a.files if k.startswith('B') and '_' not in k]
assert len(seeds)==5
for seed in seeds:
    np.testing.assert_array_equal(a[seed]-c[seed][c['watermarks'],0],b[seed])
weights=np.random.default_rng(12012).multinomial(397,np.full(397,1/397),size=5000)
def summary(v):
    return [float(v.mean()*100),*np.percentile(weights@v/397*100,[2.5,97.5]).tolist()]
res={}
for fam in ['linear','nonlinear']:
 for sig in ['digit','bit']:
    y=b[sig+'s'][1400:]
    def acc(data,flag):
        return np.array([(data[f'{seed}_{fam}_{i}_{flag}_{sig}']==y).reshape(397,-1).mean(1) for seed in seeds for i in range(3)])
    old,new,shuf=acc(a,0),acc(b,0),acc(b,1)
    res[fam+'_'+sig]=dict(raw=100*old.mean(),residual=100*new.mean(),shuffled=100*shuf.mean(),change_pp=summary((new-old).mean(0)),above_shuffle_pp=summary((new-shuf).mean(0)),per_backbone=(new.reshape(5,3,397).mean((1,2))*100).tolist())
print(json.dumps(dict(R2_sha256=r2hash,method='Paired differences in percentage points with 95% percentile intervals over 5000 resamples of 397 test images, averaging over three seeds and five backbones within image.',backbones=seeds,results=res),allow_nan=False,indent=2))
