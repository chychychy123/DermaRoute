"""Rebuild paper tables from the archived statistics and anonymous image counts.
Python 3.10+ and NumPy. Run data/verify_counts.py for the original paired intervals.
"""
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev, median
import csv
import numpy as np
out = Path(__file__).resolve().parent
data = out / "data"
def rows(name):
    with (data / (name+'.csv')).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)
def export(name, records):
    with (data/(name+'.csv')).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
def line(values,highlight=False):
    if highlight:
        values=[r'\textbf{'+(r'\boldmath ' if '$' in v else '')+v+'}' if v else '' for v in values]
    return ' & '.join(values)+r' \\'
def table(name,lines):
    (out/(name+'.tex')).write_text('\n'.join(lines+[r'\bottomrule\end{tabular*}'])+'\n',encoding='utf-8')
ds=['isic2017','isic2018','ph2']
metrics=['global_iou','global_dice','boundary_iou']
seeds=['42','43','44']
summary={(r['method'],r['dataset'],r['metric']):r for r in rows('summary')}
pairs={(r['control'],r['dataset'],r['metric']):r for r in rows('paired')}
def val(m,d,k,s='mean'):
    return float(summary[m,d,k][s])
def fmt(x):
    return f'{x:.2f}'
def signed(x):
    return (r'$-$' if x<0 else '')+fmt(abs(x))
def withsd(m,d,k):
    return fmt(val(m,d,k))+r'$\pm$'+fmt(val(m,d,k,'sample_sd'))
def ci(k,d,m):
    r=pairs[m,d,k]
    x,a,b=[float(r[z]) for z in ('delta','low','high')]
    assert abs(x-val('AB',d,k)+val(m,d,k))<1.e-9
    return (r'\phantom{$-$}' if x>=0 else '')+signed(x)+r'\,['+signed(a)+','+signed(b)+']'
names={'U':'U-Net','Ultra':'UltraLBM-UNet','deep':'Block 12','mid':'Block 6','joint':'Joint head','pair':'Two heads','A':'U + Region','B':'U + Contour','equal':'Equal logits','AB':'DermaRoute'}
# Preserve the 15 previously shown literature rows. Include all 16 in S8.
lit=list(rows('fan_v2_table1'))
cols=[d+'_'+k for d in ds for k in ('iou','dsc')]
sel=[r for r in lit if r['model']!='UltraLBM-UNet']
assert len(lit)==16 and len(sel)==15
head=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccccc@{}}\toprule',
r'& &\multicolumn{2}{c}{ISIC 2017}&\multicolumn{2}{c}{ISIC 2018}&\multicolumn{2}{c}{PH$^2$} \\',
r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
line(['Method','Reference']+['IoU','DSC']*3),r'\midrule']
def benchmarks(subset):
    L=[]
    for r in subset:
        venue=r['venue']+' '+r['year'] if r['year'] else 'Fan et al.'
        a=[r['model'],venue]
        for k in cols:
            x=fmt(float(r[k]))
            if len(subset)==len(lit) and float(r[k])==max(float(q[k]) for q in subset):
                x=r'\underline{'+x+'}'
            a.append(x+r'$\pm$'+r[k+'_sd'])
        L.append(line(a))
    return L
table('supplement/literature',head+benchmarks(lit))
def section(t,n):
    return r'\multicolumn{'+str(n)+r'}{@{}l}{\textit{'+t+r'}} \\'
ls=head+[section('Matched evaluation across seeds 42, 43 and 44',8)]
for m in ['U','AB']:
    ls.append(line([names[m],'Baseline' if m=='U' else 'Ours']+[withsd(m,d,k) for d in ds for k in metrics[:2]],m=='AB'))
ls.append(r'\addlinespace[1.5pt]')
ls.append(line([r'\multicolumn{2}{@{}l}{\textit{Gain over matched U-Net (pp)}}']+['$+'+fmt(float(pairs['U',d,k]['delta']))+'$' for d in ds for k in metrics[:2]]))
ls+=[r'\midrule',section(r'Published results~\cite{ultra}',8)]+[x.replace('Fan et al.',r'Fan et al.~\cite{ultra}') for x in benchmarks(sel)]
table('main_table',ls)
# Reconstruct foreground recall from counts using the same source and seed hierarchy.
agg=defaultdict(lambda:[0,0,0])
for rec in rows('counts'):
    key=tuple(rec[n] for n in ['method','dataset','seed','source'])
    for i,k in enumerate(['tp','fp','fn']):agg[key][i]+=int(rec[k])
for m in names:
    for d in ds:
        rec={}
        for s in seeds:
            parts=[agg[m,d,s,source] for source in (ds[:2] if d=='ph2' else [d])]
            assert abs(mean(100*t/(t+p+n) for t,p,n in parts)-val(m,d,metrics[0],'s'+s))<1e-8
            rec['s'+s]=mean(100*t/(t+n) for t,p,n in parts)
        vs=list(rec.values())
        summary[m,d,'recall']=dict(**rec,mean=mean(vs),sample_sd=stdev(vs))
for d in ds:
    for s in seeds:
        for k in metrics:
            order=['AB','B','A','U'] if k=='boundary_iou' else ['AB','A','B','U']
            assert all(val(a,d,k,'s'+s)>val(b,d,k,'s'+s) for a,b in zip(order,order[1:]))
        assert val('deep',d,'recall','s'+s)>val('mid',d,'recall','s'+s)
wide=list(metrics)+['recall']
export('matched_scores',[dict(key=m,model=names[m],dataset=d,metric=k,**{t:val(m,d,k,t) for t in ['s42','s43','s44','mean','sample_sd']}) for m in names for d in ds for k in wide])
# Fusion inputs are logits. Joint uses concatenated features and its own decoder.
modes={'U':'None','Ultra':'None','mid':'None','deep':'None','pair':'Equal','joint':'Features','A':'Spatial','B':'Spatial','equal':'Equal','AB':'Spatial'}
inputs={'U':'U','Ultra':'','mid':'C','deep':'R','pair':'RC','joint':'','A':'UR','B':'UC','equal':'URC','AB':'URC'}
ls=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccclrrrrrrrrr@{}}\toprule',
r'&\multicolumn{3}{c}{Logits}& &\multicolumn{3}{c}{ISIC 2017}&\multicolumn{3}{c}{ISIC 2018}&\multicolumn{3}{c}{PH$^2$} \\',
r'\cmidrule(lr){2-4}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}',
line(['Model','U','R','C','Fusion']+['IoU','Recall','B-IoU']*3),r'\midrule']
for m in names:
    if m in ['deep','A','equal']:ls.append(r'\midrule')
    a=[names[m]]+[(r'$\checkmark$' if j in inputs[m] else '') for j in 'URC']+[(modes[m] if modes[m]!='None' else '---')]
    for d in ds:
        for k in ('global_iou','recall','boundary_iou'):
            v=val(m,d,k)
            b=fmt(v)
            if v==max(val(j,d,k) for j in names): b=r'\underline{'+b+'}'
            a.append(b)
    ls.append(line(a,m=='AB'))
table('comparison',ls)
ls=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}\toprule',
r'&\multicolumn{3}{c}{ISIC 2017}&\multicolumn{3}{c}{ISIC 2018}&\multicolumn{3}{c}{PH$^2$} \\',
r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',line(['Predictor']+['IoU','DSC','B-IoU']*3),r'\midrule']
for m in names:
    if m in ['deep','A','equal']:ls.append(r'\midrule')
    ls.append(line([names[m]]+[withsd(m,d,k) for d in ds for k in metrics],m=='AB'))
table('supplement/all_scores',ls)
ls=[r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llll@{}}\toprule',
line(['Control']+[r'\multicolumn{1}{c}{'+n+'}' for n in ['ISIC 2017','ISIC 2018',r'PH$^2$']])]
effects=[]
for k,label in [('global_iou','Global IoU'),('boundary_iou','Boundary IoU')]:
    ls+=[r'\midrule',section(label,4)]
    for m,n in [('U','U-Net'),('B','U + C'),('A','U + R'),('pair','R + C'),('equal','Equal'),('constant',r'Mean $r$')]:
        ls.append(line([n]+[ci(k,d,m) for d in ds]))
        effects.extend([pairs[m,d,k] for d in ds])
table('effects',ls)
export('main_effects',effects)
# Change each prediction to the routed decision starting from three equal logits.
# Keep all images, within-source ratios, and paired indices for all quantities.
loc={(r['dataset'],r['metric']):r for r in rows('localization')}
c=list(rows('changes'))
extra=[]
for d,n in zip(ds,[650,808,200]):
    raw=sorted([q for q in c if q['dataset']==d],key=lambda q:(int(q['image']),q['source'],q['seed']))
    assert len(raw)==n*3*(1+(d=='ph2'))
    assert len(set((r['image'],r['source'],r['seed']) for r in raw))==len(raw)
    va=np.array([[int(q[k]) for k in ['flip','fix','band_flip','band_fix','band_size']] for q in raw],float).reshape(n,-1)
    rng=np.random.default_rng(20261031)
    w=np.ones((10001,n))
    for j in range(1,10001):
        w[j]=np.bincount(rng.integers(n,size=n),minlength=n)
    f,h,b,g,z=(w@va).reshape(len(w),-1,5).transpose(2,0,1)
    N=65536*n
    def M(v):return v.mean(1)
    for k,v in dict(changed_fraction=f/N, in_band=b/f, band_coverage=z/N,band_fixed=g/b,outside_fixed=(h-g)/(f-b),rate_inside=b/z,rate_outside=(f-b)/(N-z),fixed_fraction=h/f).items():
        vv=M(v)*100
        np.testing.assert_allclose([vv[0],*np.percentile(vv[1:],[2.5,97.5])],[float(loc[d,k][a]) for a in ['mean','low','high']],rtol=0,atol=1e-7)
    for k,v in dict(change_rate_ratio=M(b/z)/M((f-b)/(N-z)),net_inside=M(2*g-b)/n,net_outside=M(2*(h-g)-(f-b))/n,net_all=M(2*h-f)/n).items():
        lo,hi=np.percentile(v[1:],[2.5,97.5])
        extra.append(dict(dataset=d,metric=k,mean=v[0],low=lo,high=hi))
        print(d,k,round(v[0],3),round(lo,3),round(hi,3))
export('local_effects',extra)
ext={(r['dataset'],r['metric']):r for r in extra}
ls=[r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrcrr@{}}\toprule',
r' & \multicolumn{2}{c}{Changed (\%)} & & \multicolumn{2}{c}{Corrected (\%)} \\',
r'\cmidrule(lr){2-3}\cmidrule(lr){5-6}',line(['Dataset','In','Out','Ratio','In','Out']),r'\midrule']
for d,nm in zip(ds,['ISIC 2017','ISIC 2018',r'PH$^2$']):
    vs=[fmt(float(loc[d,k]['mean'])) for k in ['rate_inside','rate_outside','band_fixed','outside_fixed']]
    ls.append(line([nm,*vs[:2],fmt(ext[d,'change_rate_ratio']['mean'])+r'$\times$',*vs[2:]]))
table('bands',ls)
ls=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}\toprule',line(['Dataset','In / out rate ratio','Net in band','Net outside','Net overall']),r'\midrule']
for d,nm in zip(ds,['ISIC 2017','ISIC 2018',r'PH$^2$']):
    a=[nm]
    for k in ['change_rate_ratio','net_inside','net_outside','net_all']:
        r=ext[d,k]
        a.append(signed(r['mean'])+r'\,['+signed(r['low'])+', '+signed(r['high'])+']')
    ls.append(line(a))
table('supplement/net',ls)
ls=[r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule',
line(['Pipeline','GMACs','ms','FPS','MiB']),r'\midrule']
timing=list(rows('timing'))
for r,n in zip(rows('inference'),['unet','pair','equal','full']):
    m=r['method']
    ts=[float(j['milliseconds']) for j in timing if j['model']==n]
    assert len(ts)==200 and abs(median(ts)-float(r['median_ms']))<1e-6
    assert abs(1000/mean(ts)-float(r['serial_fps']))<1e-6
    if m=='equal':ls.append(r'\midrule')
    ls.append(line([names[m],fmt(float(r['dense_gmacs'])),fmt(median(ts)),f'{1000/mean(ts):.1f}',f'{float(r["peak_MiB"]):.1f}'],m=='AB'))
table('timings',ls)
print("All nine paired rankings verified. Localization and timing checks passed.")

# Equal image weight for the descriptive comparison. PH2 comparisons have one
# observation per image, averaging the matched predictions of the two sources.
a=defaultdict(dict)
for row in rows('counts'):
    k=row['method']
    if k not in names:continue
    tp,fp,fn=[int(row[t]) for t in ('tp','fp','fn')]
    assert tp+fp+fn>0
    a[row['dataset'],row['source'],row['seed'],int(row['image'])][k]=(tp/(tp+fp+fn),float(row['boundary_iou']))
by=[]
L=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule',
r' & \multicolumn{2}{c}{ISIC 2017} & \multicolumn{2}{c}{ISIC 2018} & \multicolumn{2}{c}{PH$^2$} \\',
r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
line(['Control']+['Wins / ties / losses','Median']*3)]
for j,metric in enumerate(['Image IoU','Boundary IoU']):
    L+=[r'\midrule',section(metric,7)]
    for k in names:
        if k=='AB':continue
        vals=[names[k]]
        for d,n in zip(ds,[650,808,200]):
            dif=100*np.array([[np.subtract(a[d,s,t,i]['AB'],a[d,s,t,i][k]) for s in (ds[:2] if d=='ph2' else [d]) for t in seeds] for i in range(n)]).mean(axis=1)[:,j]
            if j==1:assert abs(dif.mean()-float(pairs[k,d,'boundary_iou']['delta']))<1e-8
            win=int(sum(dif>1.e-8)); loss=int(sum(dif< -1.e-8)); tie=n-win-loss
            med=float(np.median(dif))
            vals.extend([f'{win} / {tie} / {loss}',signed(med)])
            by.append(dict(control=k,dataset=d,metric=metric,wins=win,ties=tie,losses=loss,median_pp=med,mean_pp=dif.mean()))
            if k=='U':print(by[-1])
        L.append(line(vals))
table('supplement/image_comparisons',L)
export('image_comparisons',by)

# Report both outcomes of both branch additions for every matched seed.
addition=[]
L=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule',
r' & & \multicolumn{2}{c}{Global IoU gain (pp)} & \multicolumn{2}{c}{Boundary IoU gain (pp)} \\',
r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
line(['Dataset','Seed','Add region','Add contour','Add region','Add contour'])]
for d,nm in zip(ds,['ISIC 2017','ISIC 2018',r'PH$^2$']):
    L+=[r'\midrule']
    for s in seeds:
        rr=[nm if s=='42' else '',s]
        for k in ['global_iou','boundary_iou']:
            gains=[val('AB',d,k,'s'+s)-val(m,d,k,'s'+s) for m in ['B','A']]
            assert min(gains)>0 and (gains[0]>gains[1] if k=='global_iou' else gains[0]<gains[1])
            rr+= [r'\underline{'+fmt(x)+'}' if x==max(gains) else fmt(x) for x in gains]
            addition.append(dict(dataset=d,seed=s,metric=k,add_region_pp=gains[0],add_contour_pp=gains[1]))
        L.append(line(rr))
table('supplement/branch_additions',L)
export('branch_additions',addition)
