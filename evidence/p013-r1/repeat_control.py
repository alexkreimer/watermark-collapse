# From src, run OPENBLAS_NUM_THREADS=1 python -B - < ../bundle/repeat_control.py
from exp013 import *
checks=np.load(O/'position_checks.npz')
n=0
for seed in b.SEEDS:
    W=weights(seed)
    pairs=checks[f'B{seed}']
    assert pairs.shape==(4096,5) and np.isfinite(pairs).all()
    print(seed,float(np.min(pairs[:,4]-pairs[:,3])))
    for k,(col,i,j,u,v) in enumerate(pairs):
        for ix,expected_value in [(int(i),u),(int(j),v)]:
            a=X[ix:ix+1]+M[k]
            h=forward(a,W)[0]
            assert h.shape==(1,16) and np.isfinite(h).all() and h[0,int(col)]==expected_value
            np.testing.assert_array_equal(h,forward(a.copy(),W)[0])
            n+=1
print('Identical repeated full embeddings',n)
