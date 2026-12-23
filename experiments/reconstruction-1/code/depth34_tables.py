"""Aggregate matched measurements, one vote per object. Accept only complete, hash-verified pairs."""
from pathlib import Path
import hashlib,sys,json,csv,statistics as stat
root=Path(sys.argv[1] if len(sys.argv)>1 else 'experiment-preview/depth34/raw')
out=Path(sys.argv[2] if len(sys.argv)>2 else 'experiments/reconstruction-1/results/depth34')
cases=['T10','T11','T12','W116','W117','W118','W101','W98']
arms='ABCDE';main=[];detail=[];depth=[]
def dump(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in r.items()})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
keys=['conflict','both','iou','part_iou','fg_psnr','fg_ssim','area']
for c in cases:
    d=root/c
    data=json.loads((d/'scores.json').read_text())
    for tag,v in data['depth'].items():
        depth.append(dict(case=c,condition=tag,iou=stat.mean(v['iou']),coverage=v['coverage'],median_aligned_mae=v['mae']))
    for seed in ([42,123,2026] if c in ('T10','W116') else [42]):
        group=(arms+('PQ' if c!='W98' else '')+('K' if c in ('W116','W118') else '')) if seed==42 else 'ADQ'
        for tag in group:
            stem=tag+str(seed)
            v=data['views'][stem]
            assert v['sha256']==sha(d/(stem+'.png')),(c,stem)
            if tag in 'CDEPQK':
                m=json.loads((d/(stem+'.json')).read_text())
                assert m['seed']==seed and m['input']==sha(d/'input.png') and m['sha256']==v['sha256']
                assert len(m['weights'])==(36 if tag in 'DEQK' else 0)
                assert m['condition']==sha(d/({'C':'R','D':'R','E':'R','P':'P','Q':'P','K':'K'}[tag]+'.png'))
            row=dict(case=c,seed=seed,arm=tag)
            for i in range(6):
                detail.append(dict(**row,view=i+1,**{k:v[k][i] for k in ['iou','part_iou','fg_psnr','fg_ssim']}))
            main.append(dict(**row,**{k:stat.mean(v[k]) if isinstance(v[k],list) else v[k] for k in keys},sha256=v['sha256']))
summary=[]
for label,cs,methods in [('all',cases,arms),('regular',cases[:7],'ABCDEPQ'),('contact',['W116','W118'],'AQK')]:
    for method in methods:
        sel=[r for r in main if r['seed']==42 and r['case'] in cs and r['arm']==method]
        baseline=[r for r in main if r['seed']==42 and r['case'] in cs and r['arm']=='A']
        assert len(sel)==len(cs)
        row=dict(sample=label,arm=method,n=len(cs))
        ok=[True]*len(cs)
        for k in keys:
            row[k]=stat.mean(x[k] for x in sel)
            if k in ('conflict','iou','fg_psnr','fg_ssim'):
                wins=[(a[k]-b[k])*(-1 if k=='conflict' else 1)>0 for a,b in zip(sel,baseline)]
                row[k+'_wins']=sum(wins)
                ok=[u and v for u,v in zip(ok,wins)]
        row['all4']=sum(ok);summary.append(row)
        print(label,method,*[round(row[k],4) for k in keys],*[row[k+'_wins'] for k in ['conflict','iou','fg_psnr','fg_ssim']],sum(ok))
dump('scores.csv',main);dump('views.csv',detail);dump('depth.csv',depth);dump('summary.csv',summary)
assert len(main)==68 and len(detail)==408
