"""Run with Python 3.10+ and numpy. Rebuild matched comparisons from the anonymous counts."""
import csv,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

D=Path(__file__).resolve().parent
def read(f):
 with (D/f).open(encoding='utf-8-sig',newline='') as fp:yield from csv.DictReader(fp)
def run():
 groups=defaultdict(dict)
 for r in read('counts.csv'):
  k=(r['dataset'],r['source'],r['seed'],r['method'])
  assert int(r['image']) not in groups[k]
  groups[k][int(r['image'])]=[int(r[c]) for c in ('tp','fp','fn')]+[float(r['boundary_iou'])]
 methods=sorted(set(k[3] for k in groups))
 assert len(methods)==22 and len(groups)==264
 ref={(r['dataset'],r['method'],r['metric']):r for r in read('summary.csv')}
 ci={(r['dataset'],r['control'],r['metric']):r for r in read('paired.csv')}
 ntests=0
 for ds,n in [('isic2017',650),('isic2018',808),('ph2',200)]:
  s=['isic2017','isic2018'] if ds=='ph2' else [ds]
  rng=np.random.default_rng(20261031)
  w=np.empty((10001,n),np.float64)
  w[0]=1
  for j in range(1,len(w)):w[j]=np.bincount(rng.integers(n,size=n),minlength=n)
  a=np.array([[groups[ds,sr,seed,m][i] for sr in s for seed in ['42','43','44'] for m in methods] for i in range(n)]).reshape(n,-1)
  tp,fp,fn,bd=(w@a).reshape(len(w),len(s),3,len(methods),4).transpose(4,0,1,2,3)
  for k,v in [('global_iou',tp/(tp+fp+fn)),('global_dice',2*tp/(2*tp+fp+fn)),('boundary_iou',bd/n)]:
   v=v.mean(1)
   for j,m in enumerate(methods):
    p=v[0,:,j]*100
    target=ref[ds,m,k]
    np.testing.assert_allclose([*p,p.mean(),p.std(ddof=1),p.min(),p.max()],[float(target[c]) for c in ['s42','s43','s44','mean','sample_sd','min','max']],rtol=0,atol=1e-8)
    if m=='AB':continue
    dif=(v[:,:,methods.index('AB')]-v[:,:,j]).mean(1)*100
    lo,hi=np.percentile(dif[1:],[2.5,97.5])
    out=ci[ds,m,k]
    np.testing.assert_allclose([dif[0],lo,hi],[float(out[c]) for c in ['delta','low','high']],rtol=0,atol=1e-8)
    ntests+=1
  print(ds,'validated',n,len(methods),flush=True)
 assert ntests==189
 print('PASS 198 summaries, 189 paired intervals')
if __name__=='__main__':run()