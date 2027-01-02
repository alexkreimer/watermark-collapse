import numpy as np, itertools,json
from pathlib import Path
from exp011 import SEEDS,write
arms=['control','treatment']
data={a:json.loads(Path('../'+a+'/scores.json').read_text())['metrics'] for a in arms}
results=[]
indices=np.array(list(itertools.product(range(5),repeat=5)))
for family,signal in itertools.product(['linear','nonlinear'],['digit','bit']):
    for prefix in ['train_','shuffled_train_','','shuffled_test_']:
        field=prefix+signal+'_accuracy'
        arrays=[]
        for arm in arms:
            values=[]
            for seed in SEEDS:
                rows=[r for r in data[arm] if r['probe']==family and r['backbone']==seed]
                assert sorted(r['seed'] for r in rows)==[0,1,2]
                values.append(np.mean([r[field] for r in rows])*100)
            arrays.append(values)
        a,b=np.asarray(arrays)
        delta=b-a
        results.append(dict(probe=family,field=field,control=a.tolist(),treatment=b.tolist(),delta=delta.tolist(),means=[float(arr.mean()) for arr in (a,b,delta)],sd=[float(arr.std(ddof=1)) for arr in (a,b)],ci95=np.percentile(delta[indices].mean(1),[2.5,97.5]).tolist()))
write(Path('../bundle/paired.json'),dict(backbones=SEEDS,method='Accuracy in percent. Average probe seeds first. Treatment minus control in percentage points. Percentile interval over all 3125 ordered paired resamples of five backbone seeds.',results=results))
print(next(r for r in results if r['probe']=='linear' and r['field']=='digit_accuracy'))
