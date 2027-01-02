import exp011 as b
from train import np, train, test, forward, x, y, code, overlay
from pathlib import Path
import json, sys, platform, shutil, hashlib, os

I, O = Path('../inputs'), Path('../bundle')
packet = json.loads(Path('../packet.json').read_text())
expected = packet['inputs']
read = lambda name: json.loads((I/name).read_text())
write = lambda name,obj: b.write(O/name,obj)
seeds = [0,1,2]
families = ['linear','nonlinear']
fit, val = np.split(np.random.default_rng(12).permutation(1400),[1120])

def verify():
    assert __debug__ and os.environ['OPENBLAS_NUM_THREADS']=='1'
    assert packet['baseline']['backbone_seeds']==b.SEEDS and packet['output_contract']['seeds']==seeds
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

def standard(A,B):
    m=A.mean(0)
    sd=np.maximum(A.std(0),1e-8)
    return (A-m)/sd,(B-m)/sd

def model(A,Y,B,seed,hidden,epochs):
    rng=np.random.default_rng(seed)
    order=np.random.default_rng(seed+100)
    k=Y.shape[1]
    dims=[16,64,k] if hidden else [16,k]
    P=[]
    for i,j in zip(dims,dims[1:]):
        P.extend([rng.normal(size=(i,j))*np.sqrt(2/i),np.zeros(j)])
    def predict(X):
        U=np.maximum(X@P[0]+P[1],0) if hidden else X
        return U@P[-2]+P[-1],U
    predict.params=P
    M=[0]*len(P)
    V=M.copy()
    t=0
    for epoch in range(1,epochs+1):
        ids=order.permutation(len(A))
        for start in range(0,len(A),140):
            ix=ids[start:start+140]
            X=A[ix]
            Z,U=predict(X)
            if k==10:
                p=np.exp(Z-Z.max(1,keepdims=True))
                D=(p/p.sum(1,keepdims=True)-Y[ix])/len(ix)
            else:
                D=(1/(1+np.exp(-Z))-Y[ix])/(len(ix)*k)
            G=[U.T@D,D.sum(0)]
            if hidden:
                R=(D@P[-2].T)*(U>0)
                G=[X.T@R,R.sum(0)]+G
            t+=1
            for j,g in enumerate(G):
                M[j]=.9*M[j]+.1*g
                V[j]=.999*V[j]+.001*g*g
                P[j]-=.01*(M[j]/(1-.9**t))/(np.sqrt(V[j]/(1-.999**t))+1e-8)
        if epoch in (10,30,60) and (B is None or epoch==epochs):
            yield epoch,predict


def decode(H,Y,seed,hidden):
    A,B=standard(H[fit],H[val])
    losses={}
    for epoch,predict in model(A,Y[fit],None,seed,hidden,60):
        z=predict(B)[0]
        target=Y[val]
        loss=np.logaddexp.reduce(z,axis=1)-(z*target).sum(1) if z.shape[1]==10 else np.logaddexp(0,z)-z*target
        losses[epoch]=float(loss.mean())
    best=min(losses,key=losses.get)
    A,B=standard(H[:1400],H[1400:])
    _,predict=next(model(A,Y,B,seed,hidden,best))
    z=predict(B)[0]
    assert np.isfinite(z).all()
    return z,predict(A)[0],predict.params,dict(epoch=best,validation_loss=losses)

def summary(a):
    n=a.shape[1]
    weights=counts if n==397 else train_counts
    return dict(mean=float(a.mean()),sd_across_seeds=float(a.mean(1).std(ddof=1)),
                ci95=np.percentile(weights@a.mean(0)/n,[2.5,97.5]).tolist(),
                per_seed=a.mean(1).tolist())

cache,log=verify()
print('All five checkpoints verified before fitting',flush=True)
O.mkdir(exist_ok=True)
write('checkpoint_log.json',dict(version='Baseline v1',inputs={p.name:b.sha(p) for p in I.iterdir() if p.name in expected},checkpoints=log))
write('split.json',dict(**b.SPLIT,fit=train[fit].tolist(),validation=train[val].tolist(),split_id=expected['split.json']))
write('environment.json',dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),command='OPENBLAS_NUM_THREADS=1 '+sys.executable+' -B exp012.py',source={p.name:b.sha(p) for p in Path('.').glob('*.py')},dataset_sha256=b.sha(Path('digits.csv.gz'))))
shutil.copyfile('exp012.py',O/'exp012.py')
ids=np.r_[train,test]
bits=(np.array([code(i) for i in ids])[:,None]>>np.arange(11,-1,-1))&1
labels=[np.eye(10)[y[train]],bits[:1400]]
truth=[y[test],bits[1400:]]
major=[np.full(397,labels[0].sum(0).argmax()),np.tile(labels[1].mean(0)>.5,(397,1))]
raw=dict(ids=ids,digits=y[ids],bits=bits,major_digit=major[0],major_bits=major[1])
counts=np.random.default_rng(12012).multinomial(397,np.full(397,1/397),size=5000)
train_counts=np.random.default_rng(12013).multinomial(1400,np.full(1400,1/1400),size=5000)
probes={}
metrics=[]
controls=[]
intervals=[]
tuning=[]
for rec in log:
    s=rec['backbone']
    H=cache[s].astype(float)
    raw[f'B{s}']=cache[s]
    probes[f'B{s}_mean']=H[:1400].mean(0)
    probes[f'B{s}_sd']=np.maximum(H[:1400].std(0),1e-8)
    train_scores=np.empty((2,2,3,2,1400))
    scores=np.empty((2,2,3,2,397))
    for seed in seeds:
        rng=np.random.default_rng(900+seed)
        perm=np.arange(1400)
        for fold in (fit,val):
            perm[fold]=rng.permutation(fold)
        raw[f'perm_{seed}']=perm
        for f,family in enumerate(families):
            base=dict(backbone=s,probe=family,seed=seed)
            for shuffle in (0,1):
                key=f'B{s}_{family}_{seed}_{shuffle}'
                for j,signal in enumerate(['digit','bit']):
                    Y=labels[j]
                    assigned=Y[perm] if shuffle else Y
                    z,train_z,params,info=decode(H,assigned,seed,f==1)
                    assert np.isfinite(train_z).all()
                    prefix=key+'_'+signal
                    for idx,arr in enumerate(params):
                        probes[prefix+f'_p{idx}']=arr
                    train_pred=train_z.argmax(1) if j==0 else (train_z>0).astype(np.uint8)
                    raw[prefix+'_train']=train_pred
                    target=assigned.argmax(1) if j==0 else assigned
                    train_scores[shuffle,f,seed,j]=(train_pred==target).reshape(1400,-1).mean(1)
                    pred=z.argmax(1) if j==0 else (z>0).astype(int)
                    raw[key+'_'+signal+'_logits']=z
                    raw[key+'_'+signal]=pred
                    tuning.append(dict(key=key,signal=signal,**info))
                    scores[shuffle,f,seed,j]=(pred==truth[j]).reshape(397,-1).mean(1)
                digit,bit=scores[shuffle,f,seed].mean(1).tolist()
                row=dict(**base,n=397,embedding_id=rec['embedding_id'],split_id=expected['split.json'],digit_accuracy=digit,bit_accuracy=bit)
                row['train_digit_accuracy'],row['train_bit_accuracy']=train_scores[shuffle,f,seed].mean(1).tolist()
                (controls if shuffle else metrics).append(row)
                if shuffle:
                    assert all(metrics[-1][k]==v for k,v in base.items())
                    for sig in ('digit','bit'):
                        metrics[-1][f'shuffled_train_{sig}_accuracy']=row[f'train_{sig}_accuracy']
                        metrics[-1][f'shuffled_test_{sig}_accuracy']=row[f'{sig}_accuracy']
    for j,signal in enumerate(['digit','bit']):
        a,c=scores[0,:,:,j]
        u,v=scores[1,:,:,j]
        m=(major[j]==truth[j]).reshape(397,-1).mean(1)
        intervals.append(dict(backbone=s,signal=signal,linear=summary(a),nonlinear=summary(c),nonlinear_minus_linear=summary(c-a),majority=summary(np.tile(m,(3,1))),linear_shuffled=summary(u),nonlinear_shuffled=summary(v),linear_minus_shuffled=summary(a-u),nonlinear_minus_shuffled=summary(c-v),linear_minus_majority=summary(a-m),nonlinear_minus_majority=summary(c-m)))
        for f,family in enumerate(families):
            real,shuf=train_scores[:,f,:,j]
            intervals[-1]['train_'+family]=summary(real)
            intervals[-1]['train_'+family+'_shuffled']=summary(shuf)
            intervals[-1]['train_'+family+'_minus_shuffled']=summary(real-shuf)
        intervals[-1]['train_nonlinear_minus_linear']=summary(train_scores[0,1,:,j]-train_scores[0,0,:,j])
    print(s,'complete',flush=True)
assert len(metrics)==len(controls)==30 and len(tuning)==120
np.savez_compressed(O/'probes.npz',**probes)
np.savez_compressed(O/'predictions.npz',**raw)
write('baselines.json',dict(majority=dict(digit_accuracy=float((major[0]==truth[0]).mean()),bit_accuracy=float((major[1]==truth[1]).mean())),shuffled=controls,method='Training majorities break ties toward the smallest value. Shuffle whole target rows within fit and validation independently, then refit using that permutation.'))
write('intervals.json',dict(method='5000 paired percentile bootstrap samples of 397 test images, RNG 12012, keeping bits together and averaging matched probe seeds 0, 1, 2 within each image. SD uses three seed accuracies. Training intervals use 1400 images and RNG 12013, conditional on fitted probes without refitting. Training labels follow assignment. Test labels are always true.',results=intervals))
write('scores.json',dict(metrics=metrics,tuning=tuning,method='Adam 0.01, batch 140, choose minimum validation CE or mean BCE at epochs 10, 30, 60 using 1120/280 split seed 12. Refit from scratch on all 1400. Recompute standardization on each fitting subset.',arrays='Rows follow train then test. Test predictions keyed B{backbone}_{family}_{seed}_{shuffle flag}_{signal}. Suffix _logits for test scores and _train for train predictions. probes.npz stores B{backbone}_mean and _sd, and _p0 onward per prediction key in alternating weight and bias order. Bits are MSB first. Embedding ID hashes raw C-order float32 bytes.'))
