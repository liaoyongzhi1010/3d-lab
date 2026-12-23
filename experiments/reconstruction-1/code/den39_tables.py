"""Aggregate paired runs. Negative geometric deltas mean fewer disagreements.
Resample entire objects, keeping both seeds together in the exploratory interval.
"""
import json, csv, random, hashlib, sys, statistics as st
from pathlib import Path
raw=Path(sys.argv[1]);out=Path(sys.argv[2])
partial='--preview' in sys.argv
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def save(name,rows):
    if partial:return
    fields=list(dict.fromkeys(k for x in rows for k in x))
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        for x in rows:w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in x.items()})
def interval(deltas):
    # Descriptive only, these objects are a small development set.
    r=random.Random(3901)
    n=len(deltas)
    means=sorted(sum(r.choices(deltas,k=n))/n for _ in range(5000))
    return means[124],means[4874]
Z=read(raw/'g09/Z42.json')
assert Z['zero_equal'] and not Z['active']
if not partial:assert sha(raw/'g09/Z42.png')==Z['rgb']
groups={'GSO':12,'YCB':4,'controlled':2}
entries={};rows=[];sources=[];test=[]
for f in sorted(raw.glob('*/links.json')):
    c=f.parent.name;links=read(f);d=f.parent;info=read(d/'source.json')
    assert sha(d/'input.png')==links['input']==info['sha_input'] and sha(d/'raw.png')==links['depth']
    if not partial:
        assert sha(d/'links.npz')==links['links']
        assert max(links['render_mae'])<.0005 and links['alpha_mae']<.035
    sources.append(dict(obj=c,source=info.get('source',info.get('archive')),filename=info.get('name',''),
        input=links['input'],depth=links['depth'],links=links['links'],gaussians=links['gaussians'],entries=links['entries'],
        max_render_mae=max(links['render_mae']),pooled_alpha_mae=links['alpha_mae']))
for f in sorted(raw.glob('*/metrics*.json')):
    b,q=read(f);d=f.parent;c=d.name;s=q['seed'];arm=q['arm'];g=q['group']
    assert q['obj']==b['obj']==c and s==b['seed'] and s in (42,123) and g==b['group']
    if not partial:
        assert (d/f'diff{arm}{s}.png').is_file()
        for r in (b,q):
            name=r['arm']+str(s);m=read(d/(name+'.json'))
            assert m['seed']==s and m['steps']==36 and m['scale']==.5
            assert r['sha256']==m['rgb']==sha(d/(name+'.png'))
            assert m.get('input',m.get('reference'))==sha(d/'input.png') and m['depth']==sha(d/'raw.png')
        assert m['links']==sha(d/'links.npz') and m['prediction']=='v_prediction' and 'A6000' in m['device']
        assert m['test']['constant_max']<.0001 and m['test']['peer_signal']>0
        trace=m['trace']
        assert len(trace)==36 and [x['index'] for x in trace if x.get('modified',0)]==list(range(3,28))
        test.append(dict(obj=c,seed=s,arm=arm,active=m['active'],strength=m['strength'],**m['test'],
                  peak_rms=max(v.get('rms',0) for v in trace),seconds=m['seconds'],sha256=m['rgb']))
    for item in (b,q):
        key=(c,s,item['arm'])
        # Pair-specific co-visible color error is only comparable within a B/arm pair.
        common={k:v for k,v in item.items() if k not in ('pair_rgb_l1','shared_fraction')}
        if key in entries:assert all(abs(v-entries[key][k])<1e-5 if isinstance(v,float) else v==entries[key][k] for k,v in common.items())
        else:entries[key]=common
    metric='err1' if g=='YCB' else 'co_conflict'
    a=dict(group=g,obj=c,seed=s,arm=arm,metric=metric,fixed=b[metric],proposed=q[metric],delta_pp=(q[metric]-b[metric])*100)
    for key in ('both_visible','both_missing','silhouette_iou','fg_ssim','fg_psnr','gt_cos','input_cos','area','err3','pair_rgb_l1'):
        if key in b:a['delta_'+key]=q[key]-b[key]
    rows.append(a)
if not partial:
    assert len(sources)==18 and len(rows)==72 and len(entries)==108 and len(test)==72
    assert len({r['sha256'] for r in test})==72
save('sources.csv',sources);save('scores.csv',list(entries.values()));save('pairs.csv',rows);save('checks.csv',test)
summary=[];paired=[]
for g,count in groups.items():
    metric='err1' if g=='YCB' else 'co_conflict'
    for s in ['all',42,123]:
        for arm in 'BGK':
            records=[r for r in entries.values() if r['group']==g and r['arm']==arm and (s=='all' or r['seed']==s)]
            if not records:continue
            if not partial:assert len(records)==count*(2 if s=='all' else 1)
            fields=[k for k in ['co_conflict','both_visible','both_missing','silhouette_iou','fg_ssim','fg_psnr','gt_cos','err0','err1','err3','area','input_cos'] if k in records[0]]
            agg={k:st.mean(x[k] for x in records) for k in fields}
            item=dict(group=g,seed=s,arm=arm,n=len(records),metric=metric,**agg)
            if arm!='B':
                paired_rows=[r for r in rows if r['group']==g and r['arm']==arm and (s=='all' or r['seed']==s)]
                delta=[r['delta_pp'] for r in paired_rows]
                per_obj=[[r for r in paired_rows if r['obj']==c] for c in sorted({x['obj'] for x in paired_rows})]
                avg=[st.mean(x['delta_pp'] for x in subset) for subset in per_obj]
                item.update(mean_delta_pp=st.mean(delta),median_delta_pp=st.median(delta),wins=sum(v<0 for v in delta),
                    joint_wins=sum(x['delta_pp']<0 and x['delta_'+('input_cos' if g=='YCB' else 'fg_ssim')]>=0 for x in paired_rows))
                if s=='all':
                    item['both_seeds']=sum(len(seq)==2 and all(x['delta_pp']<0 for x in seq) for seq in per_obj)
                    item['object_wins']=sum(v<0 for v in avg)
                    if not partial and g=='GSO':item['p025'],item['p975']=interval(avg)
            summary.append(item)
            if not partial or s=='all':print(g,s,arm,len(records),*[round(100*agg.get(k,0),4) for k in [metric,'both_visible','silhouette_iou','fg_ssim','gt_cos','input_cos']],*[item.get(k,'-') for k in ['wins','both_seeds','joint_wins']])
save('summary.csv',summary)

# A second readout uses the six generated masks only. It never uses GT or a
# prediction from TGS. Keep the two readouts separate.
if not partial:
    rays=list(csv.DictReader((raw/'rays.csv').open()))
    assert len(rays)==756
    assert len({(x['obj'],x['arm'],x['seed'],x['view']) for x in rays})==756
    for (c,s,a),v in entries.items():
        src=[r for r in rays if r['obj']==c and r['arm']==a and int(r['seed'])==s]
        assert len(src)==6 and {r['view'] for r in src}==set('123456')
        for key in ['err0','err1','err3']:
            assert abs(st.mean(float(x[key]) for x in src)-v[key])<1e-7
    save('rays.csv',rays)
    measures=[]
    for g in ['GSO','YCB','controlled','all']:
        for a in ['G','K']:
            pp=[]
            for (c,s,arm),q in entries.items():
                if arm!=a or (g!='all' and q['group']!=g):continue
                b=entries[c,s,'B']
                qual='input_cos' if q['group']=='YCB' else 'fg_ssim'
                pp.append((c,b['err1']*100,q['err1']*100,q[qual]>=b[qual]))
            ids=sorted(set(r[0] for r in pp))
            d=[t-b for c,b,t,k in pp]
            win={obj:[t<b for c,b,t,k in pp if c==obj] for obj in ids}
            both={obj:[t<b and k for c,b,t,k in pp if c==obj] for obj in ids}
            m=dict(group=g,arm=a,n=len(pp),baseline_pct=st.mean(x[1] for x in pp),proposed_pct=st.mean(x[2] for x in pp),
                delta_pp=st.mean(d),median_pp=st.median(d),wins=sum(x<0 for x in d),
                joint_wins=sum(t<b and k for c,b,t,k in pp),objects=len(ids),
                both_seeds=sum(all(r) for r in win.values()),both_seeds_joint=sum(all(r) for r in both.values()))
            measures.append(m)
    save('silhouettes.csv',measures)
