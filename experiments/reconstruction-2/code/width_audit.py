"""Verify exports, calculate paired deltas and report zero-support cases explicitly."""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
from collections import defaultdict
r=Path(sys.argv[1])
def rows(name):
    with (r/(name+'.csv')).open() as fp:return list(csv.DictReader(fp))
def write(name,data):
    with (r/(name+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)
cfg=json.loads((r/'padlock.json').read_text())
assert cfg['primary']=='Mix'
assert cfg['sha']==hashlib.sha256(b''.join(Path(__file__).with_name(n+'.py').read_bytes() for n in ['width_model','width_fit'])).hexdigest()
blind=json.loads((r/'unseen18.json').read_text())
assert blind['method']==cfg
extra={q['scene']:q for q in blind['cameras'] if q['frame']>0}
assert len(extra)==9 and all(q['frame']>q['end'] and q['frame'] not in q['excluded'] and abs(q['angle']-18)<=.5 for q in extra.values())
met=['psnr','ssim','lpips']
pairs=[];sizes=[];results=[]
for split in ['dev','test','side_dev','side_test','blind18']:
    v=rows(split+'_views')
    if split!='blind18':
        cost=rows(split+'_cost')
        if split.startswith('side'):
            assert all(int(x['steps'])==0 and int(x['added'])==17920 for x in cost)
        else:
            assert all(x['sha']==cfg['sha'] and int(x['steps'])==120 and int(x['count'])==491520 for x in cost)
    points=defaultdict(set)
    scene=defaultdict(list)
    unique=set()
    exposures=defaultdict(dict)
    for e in v:
        key=(e['scene'],e['view'],e['frame'],e['region'])
        assert (*key,e['group']) not in unique
        unique.add((*key,e['group']))
        points[key].add(int(e['pixels']))
        scene[e['scene'],e['view'],e['region'],e['group']].append([float(e[m]) for m in met])
        exposures[key[:3]][e['region']]=int(e['pixels'])
    assert all(len(u)==1 for u in points.values())
    for (k,view,i),u in exposures.items():
        assert u['full']==512*320
        if view=='source':continue
        assert sum(u[g] for g in ['original','visible','edge'])==u['full']
        assert 0<u['unseen']<=u['original']
        if split=='blind18':assert extra[k]['frame']==int(i)
        else:assert u.get('support',0)+u['unseen']+u.get('ambiguous',0)==u['original']
        if not split.startswith('side'):
            sizes.append(dict(split=split,scene=k,view=view,frame=i,original=u['original'],unseen=u['unseen'],support=u.get('support',0) if split!='blind18' else '',unknown_ratio=u['unseen']/u['original']))
    grouped=defaultdict(dict)
    for (k,view,region,g),vs in scene.items():grouped[view,region,g][k]=np.mean(vs,axis=0)
    macro=rows(split+'_macro')
    assert len(macro)==len(grouped)
    for m in macro:
        k=(m['view'],m['region'],m['group'])
        data=grouped[k]
        assert len(data)==int(m['scenes'])
        assert np.max(abs(np.mean(list(data.values()),axis=0)-np.array([float(m[z]) for z in met])))<1.1e-7
        if k[1]=='unseen':assert len(data)==(7 if 'dev' in split else 10 if k[0]=='inner' else 9)
        results.append(dict(split=split,**m))
        if k[2]!='Mix' or k[0]=='source':continue
        for (view,region,ref),vals in grouped.items():
            if (view,region)!=k[:2] or ref=='Mix':continue
            ids=sorted(data)
            assert ids==sorted(vals)
            dif=np.array([data[j]-vals[j] for j in ids])
            draw=np.random.default_rng(123).integers(len(ids),size=(10000,len(ids)))
            lo,hi=np.percentile(dif[draw].mean(1),[2.5,97.5],axis=0)
            for j,metric in enumerate(met):
                pairs.append(dict(split=split,view=view,region=region,reference=ref,metric=metric,scenes=len(ids),
                                  mean=round(dif[:,j].mean(),7),lo=round(lo[j],7),hi=round(hi[j],7),
                                  wins=int(np.sum(dif[:,j]*(1 if j!=2 else -1)>0))))
    print(split,len(v),'rows',len(exposures),'cameras',len(macro),'means')
write('all_macro',results);write('paired',pairs);write('composition',sizes)
dev={z['scene'] for z in sizes if z['split']=='dev'}
test={z['scene'] for z in sizes if z['split']=='test'}
assert len(dev)==7 and len(test)==10 and not dev&test and set(extra)<=test
assert len(rows('plates_test'))==19 and len(rows('plates_dev'))==7 and len(rows('plates_blind'))==9
print('PASS: scene split, plate counts, protocol, code hash, pixels, macro and paired validation')
