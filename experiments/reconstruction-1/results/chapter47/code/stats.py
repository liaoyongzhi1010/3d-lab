"""Validate every scored image and reproduce the paired summaries with the Python standard library."""
from pathlib import Path
import hashlib,json,csv,random,statistics,math,sys
base=Path(__file__).resolve().parents[1]
cfg=json.loads((base/'samples.json').read_text())
args=[x for x in sys.argv[1:] if x!='--partial']
root=Path(args[0]) if args else base/'raw'
dest=Path(args[1]) if len(args)>1 else base/'tables'
dest.mkdir(parents=True,exist_ok=True)
strict='--partial' not in sys.argv
groups={k:cfg[k].split() for k in ('dev','scans','synth','repeat','conflict')}
groups['extra']=groups['scans']+groups['synth']
groups['arms']=groups['repeat'][:4]
groups['tripod']=groups['repeat'][4:]
ids=groups['dev']+groups['extra']+groups['repeat']
assert len(ids)==len(set(ids))==32 and set(groups['conflict']).issubset(groups['dev'])
modes=['A','F','T','P','GT']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,rows):
    if not rows:return
    with (dest/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
        wr=csv.DictWriter(out,list(rows[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
def avg(a):return sum(a)/len(a)
def quant(sorted_values,q):
    z=q*(len(sorted_values)-1)
    i=int(z)
    return sorted_values[i]+(z-i)*(sorted_values[math.ceil(z)]-sorted_values[i])
metrics=['met3r','lpips','err1','iou','overlap','err0','err3','err1_relaxed','area']
db={};cases=[];views=[];hashes=[];hist=[]
for c in ids:
    d=root/c
    if not strict and not (d/'source.json').exists():continue
    info=read(d/'source.json')
    section=next(k for k in ['dev','scans','synth','repeat'] if c in groups[k])
    meta=dict(id=c,group=section,object=cfg['names'][c.split('s')[0]],seed=info['seed'])
    if strict:
        assert info['input_sha']==sha(d/'input.png') and info['reference_sha']==sha(d/'reference.png')
        if c in groups['extra']:
            prior=read(d/'prior.json')
            assert prior['depth']==sha(d/'raw.png')
            for k,f in [('g','gs_raw.npz'),('weight','raw.npz')]:
                if (d/f).exists():assert prior[k]==sha(d/f)
            assert read(d/'P.json')['weights']==prior['weight']
        if c=='H05':assert sha(d/'Z.png')==sha(d/'F.png')
        if c in groups['dev']+groups['extra']:hist.append(info['input_sha'])
        assert read(d/'P.json')['weights']==read(d/'T.json')['weights']==read(d/'F.json')['weights']
    for mode in modes+(['W'] if c in groups['conflict'] else []):
        p=d/('score_'+mode+'.json')
        if not strict and not p.exists():continue
        row=read(p)
        md=read(d/(mode+'.json'))
        assert row['id']==c and row['arm']==mode and row['seed']==info['seed']
        assert row['sha']==md['rgb']==sha(d/(mode+'.png')) and row['gt']==sha(d/'GT.png')
        assert [v['v'] for v in row['views']]==list(range(1,7))
        if mode!='GT':
            assert md['seed']==info['seed'] and md['reference']==info['reference_sha'] and md['steps']==36
        if mode in ('F','T','P'):
            assert sha(d/'raw.png')==md['depth']
        if mode in ('T','P'):
            assert md['trace']==[13]*36 and abs(md['amp'][1]-.125)<1e-6
        if mode=='W':
            assert md['order']==[1,4,3,2,5,6] and md['depth']==sha(d/'swap.png') and md['original']==sha(d/'raw.png')
        unit=dict(**meta,arm=mode)
        hashes.append(dict(**unit,input=info['input_sha'],reference=info['reference_sha'],depth=md.get('depth',''),out=row['sha'],gt=row['gt']))
        for v in row['views']:
            assert all(math.isfinite(v[k]) for k in metrics) and v['err0']>=v['err1']>=v['err3']>=0
            views.append(dict(**unit,**v))
        for k in metrics:assert abs(row['avg'][k]-avg([v[k] for v in row['views']]))<1.e-6
        db[c,mode]=row['avg']
        cases.append(dict(**unit,**row['avg']))
if strict:
    assert len(set(hist))==26 and len(cases)==169 and len(views)==1014
write('cases',cases);write('views',views);write('hashes',hashes)
summ=[];pairs=[];delta=[];audit=[]
for c in ids:
    d=root/c
    if not strict and not (d/'audit.json').exists():continue
    au=read(d/'audit.json')
    assert au['gt']==sha(d/'GT.png') and au['truth']==sha(d/'gt-mask.png')
    audit.append(dict(id=c,gt_extract_iou=avg(au['iou']),gt_extract_err1=avg(au['extracted'])))
write('audit',audit)
# Secondary sensitivity check only, decided after seeing the outliers.
if len(audit)==32:
    for g in ['dev','extra','conflict']:
        groups[g+'_mask90']=[v['id'] for v in audit if v['id'] in groups[g] and v['gt_extract_iou']>=.9]
for c in ids:
    for a,b in [('A','F'),('F','T'),('F','P'),('T','P'),('A','P'),('W','F')]:
        if (c,a) in db and (c,b) in db:
            delta.append(dict(id=c,contrast=a+'->'+b,**{k:db[c,b][k]-db[c,a][k] for k in metrics}))
write('delta',delta)
for label,batch in groups.items():
    if label=='repeat':continue
    for mode in modes+(['W'] if label.startswith('conflict') else []):
        if any((c,mode) not in db for c in batch):continue
        summ.append(dict(group=label,arm=mode,n=len(batch),**{k:avg([db[c,mode][k] for c in batch]) for k in metrics}))
    for a,b in [('A','F'),('F','T'),('F','P'),('T','P'),('A','P')]+([('W','F')] if label.startswith('conflict') else []):
        if any((c,a) not in db or (c,b) not in db for c in batch):continue
        n=len(batch)
        r=dict(group=label,before=a,after=b,n=n,joint=sum(all(db[c,b][k]<db[c,a][k] for k in ['met3r','lpips']) for c in batch))
        for k in metrics[:5]:
            x=[db[c,b][k]-db[c,a][k] for c in batch]
            r[k+'_mean']=avg(x);r[k+'_median']=statistics.median(x)
            r[k+'_wins']=sum(v<0 if k in ['met3r','lpips','err1'] else v>0 for v in x)
            lo=hi=''
            if label in ['dev','extra','conflict'] and strict:
                rng=random.Random(4701)
                boot=sorted(avg(rng.choices(x,k=n)) for _ in range(10000))
                lo,hi=quant(boot,.025),quant(boot,.975)
            r[k+'_lo']=lo;r[k+'_hi']=hi
        pairs.append(r)
write('summary',summ);write('paired',pairs)
print(len(cases),'scored grids,',len(views),'views')
for a in summ:
    if a['group'] in ['dev','extra','conflict']:print(a['group'],a['arm'],*[round(a[k],5) for k in metrics[:4]])
