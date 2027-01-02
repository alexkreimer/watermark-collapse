"""Read-only audit. Run from watermark-collapse using .venv/bin/python -B.
Add --full for exhaustive watermark replay. Requires the Fieldnotes vault.
"""
import os,sys
sys.dont_write_bytecode=True
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.getcwd())
if not __debug__:raise SystemExit('Enable assertions')

# Receipt integrity and Git coverage
import hashlib,json,subprocess as sp, pathlib,numpy as np
P=pathlib.Path
root=P.home()/'research/projects/watermark-collapse/current'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(*args):return sp.check_output(['git',*args]).decode().strip()
allfiles=set(get('rev-list','--objects','--all').splitlines())
blobs={z.split(' ')[0] for z in allfiles}
main={z.split(' ')[0] for z in get('rev-list','--objects','main').splitlines()}
seen=0
for path in sorted((root/'experiments').iterdir()):
 e=read(path/'record.json')['body']
 for link in e.get('links',[]):
  q,k=link.split('.H')
  assert len(read(root/'questions'/q/'record.json')['body']['hypotheses'].splitlines())>=int(k)
 if e.get('proposal'):
  prop=read(root/'proposals'/e['proposal']/'record.json')['body']
  assert prop['experiment']==e['id']
 for idx,r in enumerate(e['results'],1):
  run=path/'runs'/('%03d'%idx)
  if 'receipt' not in r:
   if r.get('archive'):
    assert read(run/'archive.json') == r['archive']
    for name,entry in r['archive'].items():
     assert sha(run/'artifacts'/name)==entry['sha256']
     assert hashlib.sha256(sp.check_output(['git','show',entry['revision']+':results/'+name])).hexdigest()==entry['sha256']
   continue
  rc=read(run/'receipt.json');sub=read(run/'submission.json');a=run/'artifacts'
  assert r['receipt']==rc and r['submission']==sub
  assert set(x.name for x in a.iterdir())==set(rc['hashes'])=={m['id'] for m in sub['artifacts']}
  for name,h in rc['hashes'].items():
   assert sha(a/name)==h;seen+=1
  rev=rc['code_revision']
  assert rev==r['code']['commit']==sub['execution']['code_revision']
  assert get('cat-file','-t',rev)=='commit'
  pinned=set(get('ls-tree','-r',rev).splitlines())
  has={x.split()[2] for x in pinned}
  assert sha(run/'source.patch')==rc['patch_digest'] and sha(run/'submission.json')==rc['submission_digest']
  print(path.name,idx,rev[:8],'onMain',sp.call(['git','merge-base','--is-ancestor',rev,'main'])==0,'n',len(rc['hashes']),'patch',sha(run/'source.patch')==rc['patch_digest'],'submission',sha(run/'submission.json')==rc['submission_digest'])
  for py in a.glob('*.py'):
   blob=get('hash-object',str(py))
   if blob not in has:
    assert (path.name,idx,py.name) in {('EXP-012',3,'compare.py'),('EXP-013',1,'repeat_control.py')}
    assert blob in main
    print(' recovered on main:',py.name)
   else:
    assert get('rev-parse',rev+':'+py.name)==blob
  for env in a.glob('*environment.json'):
   v=read(env)
   if v.get('dataset_sha256'):assert sha(P('digits.csv.gz'))==v['dataset_sha256']
   for name,h in v.get('source',{}).items():
    assert hashlib.sha256(sp.check_output(['git','show',rev+':'+name])).hexdigest()==h,name
  if path.name=='EXP-011':
   for f in list(a.glob('*.npz'))[:1]:
    with np.load(f) as z:print(f.name,z['m0'].dtype)
print(seen)


# Historical tables and baseline replay
import numpy as np, json, hashlib,csv,itertools,statistics
from pathlib import Path as P
import exp011 as base, exp010
root=P.home()/'research/projects/watermark-collapse/current/experiments'
def art(i,j=1):return root/f'EXP-{i:03d}/runs/{j:03d}/artifacts'
def read(p):return json.loads(p.read_text())
for f in P('results').glob('*.csv'):
 rows=list(csv.DictReader(f.open()))
 ident=[k for k in rows[0] if k in ['shift','seed','mode','init','stream','base','conv1','backbone_seed','head_seed','step','layer']]
 assert len(rows)==len({tuple(r[k] for k in ident) for r in rows})
 print(f,len(rows))
 if f.stem=='exp010_predictions':
  for r in rows:np.testing.assert_allclose(exp010.predict(int(r['base']),int(r['conv1'])),list(map(float,r.values())),rtol=1e-6)
  continue
 for r in rows:
  v=float(r['accuracy'])*397
  assert abs(v-round(v))<.0001
  if r.get('sigreg') and r['loss']:np.testing.assert_allclose(float(r['loss']),.98*float(r['inv'])+.02*float(r['sigreg']),rtol=4e-6)
 final=[r for r in rows if r['step']=='12000' and r.get('layer','backbone')=='backbone']
 if f.stem in ['checkpoints','lejepa','projector']:
  for m in ('fresh','repeat'):
   a=[float(r['accuracy'])*100 for r in final if r['mode']==m]
   print(m,len(a),np.mean(a),a)
 if f.stem=='p004':
  a=np.array([[float(next(r['accuracy'] for r in final if int(r['init'])==i and int(r['stream'])==j)) for j in range(3)] for i in range(3)])
  print(100*(a[1]-np.maximum(a[0],a[2])))
 if f.stem=='exp009':
  a=np.zeros((3,3,3))
  for r in final:a[int(r['backbone_seed']),int(r['head_seed']),int(r['stream'])]=float(r['accuracy'])
  print([int((x[1]-np.maximum(x[0],x[2])>=.3).sum()) for x in (a,a.transpose(1,0,2))])
for j in [1,2]:
 a=art(11,j)
 for s in base.SEEDS:
  for t in base.STEPS:
   f=a/f'B{s}-{t}.npz'
   with np.load(f) as d:
    for k in ['train','test']:np.testing.assert_array_equal(d[k],base.SPLIT[k])
    h,z=base.frozen([d[f'W{i}'] for i in range(3)],[d[f'head{i}'] for i in range(10)],[[d['bn0'],d['bn1']],[d['bn2'],d['bn3']]])
    np.testing.assert_array_equal(h,d['backbone_output'])
    np.testing.assert_array_equal(z,d['projector_output'])
    if j==2:
     with np.load(art(11)/f.name) as prev:
      for k in ['W0','W1','W2','backbone_output','projector_output']: np.testing.assert_array_equal(prev[k],d[k])
print('110 checkpoints all reloaded')


# Probe predictions and paired intervals
from train import train,test,x,y,overlay,code,forward
ids=np.r_[train,test];bits=(np.array([code(i) for i in ids])[:,None]>>np.arange(11,-1,-1))&1
def raw(path):
 with np.load(path) as z:
  w=[z[f'W{i}'] for i in range(3)]
  return np.vstack([forward((.6*x[part]-.2).astype('f')+overlay(part,'repeat').astype('f'),w)[0] for part in [train,test]])
orig={s:raw(art(11,2)/f'B{s}-12000.npz') for s in base.SEEDS}
def probes(i,j=1,prefix=''):
 a=art(i,j)
 d=np.load(a/(prefix+'predictions.npz'))
 sp=read(a/(prefix+'split.json'))
 assert not set(sp['fit'])&set(sp['validation']) and sorted(sp['fit']+sp['validation'])==sorted(train)
 np.testing.assert_array_equal(d['ids'],ids);np.testing.assert_array_equal(d['digits'],y[ids]);np.testing.assert_array_equal(bits,d['bits'])
 scores=read(a/(prefix+'scores.json'))
 controls=read(a/(prefix+'baselines.json'))['shuffled']
 assert all(t['epoch']==int(min(t['validation_loss'],key=t['validation_loss'].get)) for t in scores['tuning'])
 assert len(scores['metrics'])==len(controls)==30
 trained=np.load(a/(prefix+'probes.npz')) if (a/(prefix+'probes.npz')).exists() else None
 for seed in base.SEEDS:
  name=f'B{seed}'
  h=orig[seed]
  if i==12 and j==3:
   ctr=np.load(a/'centers.npz')
   h=h-ctr[name][ctr['watermarks'],0]
  if i>=14 and (i==14 or prefix=='treatment-'):
   f=a/(prefix+name+'.npz')
   h=raw(f)
   z=np.load(f)
   np.testing.assert_array_equal(h[1400:],z['backbone_output'])
   assert z['losses'].shape==(12000,3) and np.isfinite(z['losses']).all()
   if i>=15:
    b=np.load(art(11,2)/f'{name}-12000.npz')
    for k in ('rng','projections','offsets'):assert str(b[k])==str(z[k])
   if i==15: assert z['changed'].sum()==755714
  np.testing.assert_array_equal(d[name],h)
  if trained:
   np.testing.assert_array_equal(trained[name+'_mean'],h[:1400].astype(float).mean(0))
   H=(h.astype(float)-trained[name+'_mean'])/trained[name+'_sd']
  for r in [r for r in scores['metrics'] if r['backbone']==seed]:
   fam=r['probe'];ps=r['seed']
   assert hashlib.sha256(h.tobytes()).hexdigest()==r['embedding_id']
   perm=d[f'perm_{ps}']
   assert sorted(perm)==list(range(1400))
   for flag in range(2):
    row=next(u for u in controls if u['backbone']==seed and u['probe']==fam and u['seed']==ps) if flag else r
    for sig in ('digit','bit'):
     key=f'{name}_{fam}_{ps}_{flag}_{sig}'
     for tr in ([0,1] if trained else [0]):
      if trained:
       A=H[:1400] if tr else H[1400:]
       z=A@trained[key+'_p0']+trained[key+'_p1']
       if fam=='nonlinear':z=np.maximum(z,0)@trained[key+'_p2']+trained[key+'_p3']
       if not tr:np.testing.assert_allclose(z,d[key+'_logits'],atol=1e-11,rtol=1e-11)
      else:z=d[key+'_logits']
      pred=z.argmax(1) if sig=='digit' else z>0
      np.testing.assert_array_equal(pred,d[key+('_train' if tr else '')])
      truth=d[sig+'s']
      target=(truth[perm] if flag else truth[:1400]) if tr else truth[1400:]
      acc=(pred==target).mean()
      assert abs(acc-row[('train_' if tr else '')+sig+'_accuracy'])<1e-12
      if flag and trained:assert abs(acc-r[('shuffled_train_' if tr else 'shuffled_test_')+sig+'_accuracy'])<1e-12
 print(i,j,prefix,'verified')
 return scores['metrics']
for j in [1,2,3]:probes(12,j)
checks=0
for i,j in [(14,1),(15,1),(16,1),(14,2)]:
 if j==2 and not art(i,j).is_dir():continue
 data={arm:probes(i,j,arm+'-') for arm in ('control','treatment')}
 if i==14 and j==2:
  old=read(art(14)/'training.json')['runs']
  repeat=read(art(i,j)/'training.json')['runs']
  assert len(repeat)==len(old)==10
  for row in repeat:
   prev,=[r for r in old if r['file']==row['file']]
   assert (row['start'],row['stream'])==(prev['start'],prev['stream'])
   assert sha(art(i,j)/row['file'])==row['sha256']
   with np.load(art(i,j)/row['file']) as z:
    assert all(z[f'{key}{k}'].dtype==np.float32 for key in ('m','v') for k in range(13))
 pairs=read(art(i,j)/'paired.json')['results']
 checks+=len(pairs)
 assert len(pairs)==16
 for r in pairs:
  for arm in data:
   vals=[np.mean([x[r['field']] for x in data[arm] if x['probe']==r['probe'] and x['backbone']==s])*100 for s in base.SEEDS]
   np.testing.assert_allclose(vals,r[arm])
  delta=np.subtract(r['treatment'],r['control'])
  np.testing.assert_allclose(delta,r['delta'])
  np.testing.assert_allclose(np.percentile([sum(a)/5 for a in itertools.product(delta,repeat=5)],[2.5,97.5]),r['ci95'],atol=1e-10)
print(checks,'paired intervals verified')


# First-step optimizer precision comparison
from projector import forward,project,backproject,objective,backward
from train import x,train,overlay
with np.load(art(11,2)/'B8949617-0.npz') as d,np.load(art(11,2)/'B8949617-1.npz') as ref:
 g=lambda k,n:[d[k+str(i)] for i in range(n)]
 w,p,bn=g('W',3),g('head',10),g('bn',4)
 rng,off,pr=[np.random.default_rng(0) for _ in range(3)]
 for name,z in zip(('rng','offsets','projections'),[rng,off,pr]):z.bit_generator.state=json.loads(str(d[name]))
 ids=np.tile(rng.choice(train,64,replace=False),2)
 padded=np.pad((.6*x-.2).astype('f'),((0,0),(2,2),(2,2)),constant_values=-.2)
 bank=np.stack([padded[:,i:i+16,j:j+16] for i in (0,2,4) for j in (0,2,4)])
 h,cache=forward(bank[off.integers(9,size=128),ids]+overlay(ids,'repeat').astype('f'),w)
 z,saved=project(h,p,[bn[:2],bn[2:]],True)
 A=pr.standard_normal((16,256),dtype='f')
 A/=np.linalg.norm(A,axis=0)
 _,grad,*_=objective(z.reshape(2,64,16),A)
 dh,grads=backproject(grad.reshape(z.shape),p,saved)
 for mode in (0,1):
  errs=[]
  for j,gg in enumerate(backward(dh,w,cache)+grads):
   m=.9*(d[f'm{j}'] if mode else 0)+.1*gg
   v=.999*(d[f'v{j}'] if mode else 0)+.001*gg*gg
   arr=(w+p)[j].copy()
   arr-=.003*m/(1-.9)/(np.sqrt(v/(1-.999))+1e-8)
   errs.extend(abs(arr-(ref[f'W{j}'] if j<3 else ref[f'head{j-3}'])).flatten())
  if mode==0:assert np.count_nonzero(errs)==0 and m.dtype==np.float32
  print(mode,m.dtype,np.count_nonzero(errs),len(errs),max(errs))
for i in (14,15,16):
 print(i,[(f.name,str(np.load(f)['m0'].dtype)) for f in art(i).glob('*-B*.npz')])
if '--full' in sys.argv:
    from train import forward, x, train, test
    from train import T
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    X=(.6*x-.2).astype('f')
    M=np.tile(T,(1,2,2)).astype('f')
    ranges=np.load(art(13)/'ranges.npz')
    centers=np.load(art(12,3)/'centers.npz')
    position=np.load(art(13)/'position_checks.npz')
    fit=np.random.default_rng(12).permutation(1400)[:1120]
    def check(job):
     seed,start=job; name=f'B{seed}'
     with np.load(art(11,2)/f'{name}-12000.npz') as d:
      w=[d[f'W{i}'] for i in range(3)]
     a13=art(13)
     R=np.load(a13/'ranges.npz')[name];C=np.load(art(12,3)/'centers.npz')[name]
     pairs=np.load(a13/'position_checks.npz')[name]
     total=np.zeros((1797,16));q=0.;u=0.
     for k in range(start,start+1024):
      a=X+M[k];h=forward(a[train],w)[0]
      assert np.array_equal(h.mean(0,dtype=float),C[k,0])
      assert np.array_equal(h[fit].mean(0,dtype=float),C[k,1])
      H=np.vstack([h,forward(a[test],w)[0]])
      assert np.array_equal(np.ptp(H,axis=0),R[k])
      col,i,j,lo,hi=pairs[k]
      assert hi>lo
      for ix,target in [(int(i),lo),(int(j),hi)]:
       B=a[ix:ix+1].copy()
       z=forward(B,w)[0]
       assert z[0,int(col)]==target and np.array_equal(z,forward(B.copy(),w)[0])
      F=H.astype(float);total+=F;q+=np.sum(F*F);u+=np.sum((F-F.mean(0))**2)
     return total,q,u
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('fork')) as pool:
     vals=[]
     for seed in base.SEEDS:
      ts,qs,us=zip(*pool.map(check,[(seed,k) for k in range(0,4096,1024)]))
      vals.append([sum(qs)/(4096*1797),2*sum(us)/(4096*1796),2*(sum(qs)-np.sum(sum(ts)**2)/4096)/(4095*1797)])
      print(seed,'ok',flush=True)
     print(np.sqrt(np.mean(vals,0)))
print("Audit finished. Inspect Git coverage, digests and precision above.")

