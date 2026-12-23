"""Export the whole frozen cohort. No seed, input or camera exclusion."""
from pathlib import Path
import sys,csv,json,hashlib
from statistics import mean
root,out=map(Path,sys.argv[1:3])
codes=['X%02d'%i for i in range(1,9)]
arms=['A','B','H','G','Gmask']
scores=[];views=[];details=[];manifest=[]
def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
for c in codes:
    d=root/c
    def read(n):return json.loads((d/(n+'.json')).read_text())
    def sha(n):return hashlib.sha256((d/(n+'.png')).read_bytes()).hexdigest()
    src=read('source')
    assert src['input_sha256']==sha('input')==read('fuse')['ref']
    assert read('fuse')['a']==sha('A')
    assert read('fuse')['si']==sha('SI')
    manifest.append(src)
    by={v['arm']:v for v in read('audit-ABGH')}
    assert set(by)==set(arms[:-1])
    z=read('depth_iou')
    details.append(dict(case=c,name=src['object_id'],**{k+'_iou':mean(v) for k,v in z.items()},
                        **{a+'_direct_f':read(a+'direct')['fscore'] for a in ['H','G']},
                        **{a+'_f':read(a+'-mesh')['fscore'] for a in arms},
                        removed_pixels=sum(read('removed')),fallback=read('fuse')['fallback']))
    for tag in arms:
        tag0='G' if tag=='Gmask' else tag
        v=by[tag0];mesh=read(tag+'-mesh')
        assert mesh['sha256']==v['sha256']==sha(tag0) and src['object_id']==v['name']
        row=dict(case=c,object=v['name'],arm=tag,seed=v['seed'],fscore=mesh['fscore'],cd=mesh['cd'],
                 precision=mesh['precision'],recall=mesh['recall'])
        for seg in ['u2','bg']:
            r=v[seg]
            row.update({seg+'_'+k:mean(r[k]) if k in ['loo','iou'] else r[k] for k in ['loo','iou','conflict','both','unsupported']})
            if tag=='Gmask':continue
            for i in range(6):
                views.append(dict(case=c,arm=tag,view=i+1,seg=seg,**{k:r[k][i] for k in ['loo','iou','area','rejected']}))
        row.update(rgb_l1=v['rgb_l1'],common=v['common'],view_sha=v['sha256'],mesh_sha=mesh['mesh_sha'])
        scores.append(row)
assert len(scores)==40 and len(views)==384
table('inputs',manifest);table('scores',scores);table('views',views);table('details',details)
rows={k:[r for r in scores if r['arm']==k] for k in arms}
stats=[]
cols=list(scores[0])[4:-2]
for k in arms:
    stats.append(dict(arm=k,n=len(rows[k]),**{col:mean(x[col] for x in rows[k]) for col in cols}))
    print(k,*[round(stats[-1][m],5) for m in ['fscore','cd','u2_loo','u2_iou','u2_conflict','u2_both','bg_conflict','bg_loo','u2_unsupported']])
table('summary',stats)
deltas=[]
for left,right in [('B','A'),('H','A'),('G','A'),('G','H'),('Gmask','G'),('Gmask','A')]:
    v=[]
    for a,b in zip(rows[left],rows[right]):
        assert a['case']==b['case']
        d=dict(case=a['case'],trial=left,control=right,**{col:a[col]-b[col] for col in cols})
        d.update(joint=d['fscore']>0 and d['u2_conflict']<0,strict=d['fscore']>0 and d['u2_conflict']<0 and d['u2_both']>0)
        v.append(d)
    print(left,right,'F/co/covered/loo/joint/strict',*[sum(x[k]*s>0 for x in v) for k,s in [('fscore',1),('u2_conflict',-1),('u2_both',1),('u2_loo',1),('joint',1),('strict',1)]],','.join(x['case'] for x in v if x['strict']))
    deltas+=v
table('paired',deltas)
print('SI/H/G mask IoU and H/G direct',*[round(mean(x[k] for x in details),5) for k in ['SI_iou','H_iou','G_iou','H_direct_f','G_direct_f']])
for r in details:print(r['case'],*[round(r[a+'_f'],3) for a in arms])

controls=[]; patches=[]; repeats=[]
for c in codes:
    d=root/c
    test=read('size-control')
    for k,v in test.items():
        controls.append(dict(case=c,arm=k,**v))
    for k in arms[:-1]:
        mg=next(x for x in scores if x['case']==c and x['arm']==k)
        assert abs(mg['u2_conflict']-test[k]['conflict'])<1e-8
    patch=read('patch')
    for k in arms[:-1]:
        p=patch[k]
        patches.append(dict(case=c,arm=k,src=patch['src'],dst=patch['dst'],n=patch['n'],xyxy_src=' '.join(map(str,patch['box1'])),
            xyxy_dst=' '.join(map(str,patch['box2'])),xor=p['xor'],both=p['both'],local_conflict=p['xor']/patch['n'],local_both=p['both']/patch['n'],pair_conflict=p['pair']))
table('size',controls)
table('patches',patches)
for c in ['X08','X06']:
    for seed in (42,123,2026):
        d=(root if seed==42 else root/'repeats'/str(seed))/c
        data={v['arm']:v for v in read('audit-ABGH' if seed==42 else 'audit-AHG')}
        assert read('fuse')['a']==sha('A')
        for tag in 'AHG':
            t=data[tag]
            assert t['sha256']==sha(tag) and t['seed']==seed
            assert read(tag+'/generate')['options']['seed']==seed
            assert read(tag+'/fusion48/mesh')['options']['seed']==42
            item=dict(case=c,seed=seed,arm=tag,f=t['fscore'],cd=t['cd'],conflict=t['u2']['conflict'],coverage=t['u2']['both'],
                      loo=mean(t['u2']['loo']),iou=mean(t['u2']['iou']),bg_conflict=t['bg']['conflict'],sha256=t['sha256'])
            repeats.append(item)
table('repeat',repeats)
for c in ('X08','X06'):
    for k in 'AHG':
        z=[r for r in repeats if r['case']==c and r['arm']==k]
        print(c,k,*[round(mean(t[f] for t in z),4) for f in ('f','conflict','coverage','loo','iou')])
