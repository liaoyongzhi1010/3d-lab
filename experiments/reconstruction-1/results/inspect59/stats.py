"""Offline audit. Each object, not each view or each repeat, is one resampling unit."""
from pathlib import Path
import csv,json,hashlib,random,sys
from statistics import mean
def read(f):return json.loads(Path(f).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dump(f,rows):
    with open(f+'.csv','w') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
pool=read('pool.json');add=read('supplement/pool.json');rep=read('plan.json')['repeat'][0]['ids']
anchors=['N10','N24']
names={k:v['name'] for k,v in {**pool,**add}.items()}
names.update(N10='五灯支架',N24='五齿工具')
arms='AFK';cols=['met3r','lpips','iou','overlap']
data={};cases=[];views=[];pairs=[];hashes=[]
def verify(i,n,tag):
    root=Path('supplement') if i in add else Path('.')
    s=root/'data'/i;d=root/'runs'/f'{i}-{n}';src=read(s/'source.json')
    if not (d/'score_K.json').exists() and '--partial' in sys.argv:return
    ref=sha(s/'reference.png');source=sha(s/'input.png');depth=sha(s/'raw.png');gt=sha(s/'GT.png')
    assert src['input_sha']==source and src['reference_sha']==ref
    if i not in anchors:
        ok=read(s/'checked.json')
        assert gt==ok['gt'] and ok['mask']==sha(s/'gt-mask.png') and ok['A']==sha(s/'A.png')
        assert read(s/'depth.json')['sha']==depth and read(s/'depth.json')['input']==source
    mask=read(d/'mask.json')
    assert mask['seed']==n and len(mask['gaps'])==6
    meta={'group':tag,'id':i,'name':names[i],'seed':n}
    outs=[]
    for a in arms:
        src0=s if a=='A' and n==42 else d
        z=read(src0/(a+'.json'));q=read(d/('score_'+a+'.json'));im=sha(src0/(a+'.png'))
        assert im==z['rgb']==q['sha'] and z['steps']==36 and z['reference']==ref
        assert z['seed']==q['seed']==n and z['arm']==q['arm']==a and q['id']==d.name and q['gt']==gt
        if a=='A':assert mask['A']==im
        if src0==d:assert z['device']=='NVIDIA RTX A6000' and z['input']==source and z['id']==i
        if a!='A':assert z['depth']==depth
        if a=='K':assert z['trace']==[13]*36 and mask['strength']==z['strength']
        assert [v['v'] for v in q['views']]==[1,2,3,4,5,6]
        for k in cols:assert abs(mean(v[k] for v in q['views'])-q['avg'][k])<1e-6
        m={**meta,'arm':a}
        cases.append({**m,**{k:q['avg'][k] for k in cols}})
        hashes.append({**m,'reference':ref,'input':source,'rgb':im,'depth':depth if a!='A' else '','GT':gt})
        views.extend([{**m,'view':v['v'],**{k:v[k] for k in cols}} for v in q['views']])
        data[i,n,a]=q['avg'];outs.append(im)
    if not sum(mask['gaps']):assert outs[1]==outs[2]
    add_pair(meta,dict(changed=int(outs[1]!=outs[2]),gap_px=sum(mask['gaps'])))
def add_pair(meta,extra):
    i=meta['id'];n=meta['seed']
    row={**meta,**extra}
    for k in cols:
        for a in arms:row[k+'_'+a]=data[i,n,a][k]
        row[k+'_KF']=row[k+'_K']-row[k+'_F']
    row['both']=int(max(row['met3r_KF'],row['lpips_KF'])< -1e-7)
    row['beats_AF']=int(row['both'] and all(row[k+'_K']-row[k+'_A']< -1e-7 for k in cols[:2]))
    pairs.append(row)
for i in pool:verify(i,42,'screen')
for i in rep:
    for n in [123,2026]:verify(i,n,'repeat')
for i in add:
    for n in [42,123,2026]:verify(i,n,'supplement')
for i in anchors:
    for n in [2718,31415]:verify(i,n,'anchor')
new=len(pairs)
assert '--partial' in sys.argv or (new==38 and len(views)==684 and len(cases)==114)
for r in csv.DictReader(open('reference.csv')):
    if r['id'] in anchors and r['arm'] in arms:
        data[r['id'],int(r['seed']),r['arm']]={k:float(r[k]) for k in cols}
for i in anchors:
    for n in [42,123,2026]:
        add_pair(dict(group='previous',id=i,name=names[i],seed=n),dict(changed='',gap_px=''))
dump('pairs',pairs);dump('cases',cases);dump('views',views);dump('hashes',hashes)
summary=[];objects=[]
def interval(z):
    rng=random.Random(5901)
    r=sorted(sum(rng.choices(z,k=len(z)))/len(z) for _ in range(10000))
    return r[249],r[9749]
for g,ids,seeds in [('screen',list(pool),[42]),('repeat',rep,[42,123,2026]),('add',list(add),[42,123,2026]),('anchor_new',anchors,[2718,31415]),('anchor_all',anchors,[42,123,2026,2718,31415])]:
    rows=[r for r in pairs if r['id'] in ids and r['seed'] in seeds]
    if len(rows)!=len(ids)*len(seeds):continue
    obj=[]
    for i in ids:
        one=[r for r in rows if r['id']==i]
        p=dict(group=g,id=i,name=names[i],seeds=len(one),both=sum(r['both'] for r in one),beats_AF=sum(r['beats_AF'] for r in one))
        for k in cols:
            for a in ['A','F','K','KF']:p[k+'_'+a]=mean(r[k+'_'+a] for r in one)
            p[k+'_wins']=sum(r[k+'_KF']*(1 if k in ['iou','overlap'] else -1)>1e-7 for r in one)
        obj.append(p);objects.append(p)
    q=dict(group=g,objects=len(ids),pairs=len(rows),both=sum(r['both'] for r in rows),beats_AF=sum(r['beats_AF'] for r in rows),every=sum(r['both']==len(seeds) for r in obj))
    for k in cols[:3]:
        for a in ['A','F','K','KF']:q[k+'_'+a]=mean(r[k+'_'+a] for r in obj)
        v=[r[k+'_KF'] for r in obj];l,h=interval(v)
        q[k+'_lo']=l;q[k+'_hi']=h
        q[k+'_wins']=sum(r[k+'_wins'] for r in obj)
        q[k+'_ties']=sum(abs(r[k+'_KF'])<=1e-7 for r in rows)
    summary.append(q)
    print(g,q['pairs'],q['both'],q['every'],*[round(q[k],6) for k in ('met3r_F','met3r_K','met3r_lo','met3r_hi','lpips_F','lpips_K','lpips_lo','lpips_hi')])
dump('summary',summary);dump('objects',objects)
screen=[r for r in pairs if r['group']=='screen']
dump('sensitivity',[dict(excluded=x['id'],**{k:mean(r[k+'_KF'] for r in screen if r!=x) for k in cols[:3]}) for x in screen])
print(new,'complete new triplets checked')
