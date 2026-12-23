"""Rebuild paired tables from the raw experiment package. Python standard library only."""
from pathlib import Path
from statistics import mean, median
import json, hashlib, sys, csv, shutil
raw=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in r.items()})
sources=[];fields=[]
for file in sorted(raw.glob('*/source.json')):
    d=file.parent;obj=d.name
    src=read(file);meta=read(d/'calibration.json')
    assert sha(d/'original.jpg')==src['sha256']
    assert sha(d/'input.png')==src['sha_input']==meta['input']
    seg=src.get('mask_model','birefnet-general-lite' if obj in ['rotor','arch','wing','chain'] else 'u2net')
    sources.append(dict(obj=obj,mask_model=seg,crop195x130=' '.join(map(str,src['box'])),
                        **{k:src[k] for k in ['archive','name','sha256','sha_input','url']}))
    stable=d/'stability.json'
    flip=read(stable) if stable.exists() else None
    fields.append(dict(obj=obj,source_before=meta['source_before'],source_after=meta['source_best'] if meta['accepted'] else meta['source_before'],
                       accepted=int(meta['accepted']),raw_conf=meta['raw']['confidence'],opt_conf=meta['opt']['confidence'],
                       flip_iou=mean(flip['iou']) if flip else '',flip_depth_agreement=mean(flip['depth_agree']) if flip else ''))
assert len(sources)==18
save('sources.csv',sources);save('geometry.csv',fields)
print('Source',mean(r['source_before'] for r in fields),mean(r['source_after'] for r in fields),sum(r['accepted'] for r in fields))
if '--sources' in sys.argv:sys.exit(0)
for fname in ['results.csv','views.csv','control.json']:
    if (raw/fname).resolve()!=(out/fname).resolve():shutil.copyfile(raw/fname,out/fname)
R=list(csv.DictReader((out/'results.csv').open()))
V=list(csv.DictReader((out/'views.csv').open()))
assert len(R)==123 and len(V)==6*len(R),len(R)
ids=set()
for row in R:
    obj,a,s=row['obj'],row['arm'],row['seed']
    assert (obj,a,s) not in ids
    ids.add((obj,a,s))
    d=raw/obj
    rec=read(d/(a+s+'.json'))
    assert rec['rgb']==sha(d/(a+s+'.png'))==row['sha256']
    assert rec['case']==obj and rec['arm']==a and rec['seed']==int(s)
    assert rec['reference']==sha(d/'input.png')
    if a!='A':assert rec['depth']==sha(d/('raw.png' if a=='B' else 'opt.png'))
    if a in 'DF':assert rec['weight']==sha(d/('stable-weight.png' if a=='F' else 'opt-weight.png'))
    vs=[v for v in V if all(v[k]==row[k] for k in ['obj','arm','seed'])]
    assert sorted(int(v['view']) for v in vs)==[1,2,3,4,5,6]
    for key in ['err0','err1','err3','err1_relaxed','pixels']:
        assert abs(mean(float(x[key]) for x in vs)-float(row[key]))<.00001
        row[key]=float(row[key])
    assert row['err0']>=row['err1']>=row['err3']
summary=[]
for seed,n,arms in [(42,10,'ABCDF'),(123,8,'ABCDF'),(777,3,'ABCDF')]:
    records={(r['obj'],r['arm']):r for r in R if int(r['seed'])==seed}
    objs=sorted(k for k,a in records if a=='D')
    assert len(objs)==n
    for a in arms:
        vals=[records[k,a] for k in objs]
        wins=lambda b:sum(int(records[k,a]['err1']<records[k,b]['err1']) for k in objs)
        summary.append(dict(seed=seed,n=n,arm=a,**{col:mean(x[col] for x in vals) for col in ['err0','err1','err3','err1_relaxed','pixels']},
                            median_err1=median(x['err1'] for x in vals),lower_vs_A=wins('A') if a!='A' else '',
                            lower_vs_B=wins('B') if a!='B' else '',lower_vs_D=wins('D') if a!='D' else ''))
    for k in objs:print(k,seed,*[round(records[k,a]['err1']*100,3) for a in arms])
save('summary.csv',summary)

# Each object counts once in the object-balanced result, irrespective of repeats.
from collections import defaultdict
pairs=defaultdict(dict)
for r in R:pairs[r['obj'],r['seed']][r['arm']]=r
matched=[dict(obj=c,seed=s,**{k:v[k]['err1'] for k in 'ABCDF'}) for (c,s),v in sorted(pairs.items(),key=lambda it:(int(it[0][1]),it[0][0])) if 'D' in v]
assert len(matched)==21
save('pairs.csv',matched)
names=sorted(set(r['obj'] for r in matched))
balanced=[dict(obj=n,**{a:mean(x[a] for x in matched if x['obj']==n) for a in 'ABCDF'}) for n in names]
save('per_object.csv',balanced)
for data in [matched,balanced]:
    print(len(data),[(a,round(mean(t[a] for t in data)*100,4),sum(x[a]<x['A'] for x in data),sum(x[a]<x['B'] for x in data)) for a in 'ABCDF'])
