"""Read per-run metrics, check pair integrity and produce the descriptive tables."""
import sys,csv,json,hashlib
from pathlib import Path
from statistics import mean
root,out=map(Path,sys.argv[1:3])
families={'chairs':'W116 W118 W117 W100 W101 W102 W103 W119','ladders':'W104 W105 W106','pegs':'W96 W97 W98','diagnostic':'W112 G17'}
rows=[];depth=[];perview=[];sl=[]
def table(target,data):
    with (out/target).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def avg(sub,k):return mean(x[k] for x in sub)
for family,cases in families.items():
    for c in cases.split():
        d=root/c
        def get(n):return json.loads((d/(n+'.json')).read_text())
        base=get('baseline')
        params=get('parameters') if family!='diagnostic' else {}
        vs=get('views_metrics') if c!='G17' else {}
        for k,item in get('condition_metrics').items():
            depth.append(dict(case=c,family=family,source=k,mean_iou=item['mean_iou'],mean_mae=item['mean_mae'],
                **{'iou_'+str(i+1):v for i,v in enumerate(item['iou'])},**{'mae_'+str(i+1):v for i,v in enumerate(item['mae'])}))
        for seed in ([42,123,2026] if c in ['W116','W118'] else [42]):
            suf='' if seed==42 else str(seed)
            arms=['A','B']
            if family!='diagnostic':arms+=['fit','fitmask']
            if c in ['W116','W117','W118']:arms+=['Amask']+(['GTdepth'] if seed==42 else [])
            if c in ('W116','W118','W97','W105','W100','W101') and seed==42:arms+=['nosimask']
            if seed==42:arms+=['oracle']
            for arm in arms:
                name=arm+suf
                key={'Amask':'A','fitmask':'fit','oracle':'GT'}.get(arm,arm)+suf
                file=d/(key+'.png')
                val=vs.get(key,{})
                if name in ('A','oracle'):
                    score=base['A42' if name=='A' else 'oracle'].copy()
                    score.update(get('data')['rows'][1 if name=='A' else 2])
                else:
                    score=get(name+'-score')
                    assert hashlib.sha256(file.read_bytes()).hexdigest()==score['views_sha'],file
                rows.append(dict(case=c,family=family,seed=seed,arm=arm,mesh_f=score['fscore'],mesh_cd=score['cd'],
                    apertures=score.get('apertures'),truth_apertures=base['truth'].get('apertures'),
                    raw_loo=val.get('mean_loo'),raw_gt_iou=val.get('mean_iou'),hole_mae=val.get('hole_mae'),
                    unsupported=val.get('mean_unsupported'),chroma_only_loo=val.get('chroma_loo'),
                    view_sha=hashlib.sha256(file.read_bytes()).hexdigest()))
                if val and arm not in ('Amask','fitmask'):
                    for j in range(6):
                        perview.append(dict(case=c,seed=seed,arm=arm,view=j+1,**{n:val[n][j] for n in ('iou','loo','holes','gt_holes','unsupported')}))
        if family!='diagnostic':
            one=[x for x in rows if x['case']==c and x['seed']==42]
            scores={x['arm']:x['mesh_f'] for x in one}
            sl.append(dict(case=c,family=family,predicted_parts=params.get('posts',params.get('count')),
                           **get('ablation'),multi_iou=get('multistart')['iou'] if family=='chairs' else None,proxy_f=get('proxy_metrics')['fscore'],**{arm+'_f':scores.get(arm) for arm in ['A','B','fit','fitmask','nosimask']}))
table('cases.csv',rows);table('conditions.csv',depth);table('perview.csv',perview);table('ablation.csv',sl)
summary=[]
for family in ['chairs','ladders','pegs','all','paired']:
    sub=[r for r in rows if (r['case'] in ('W116','W118') if family=='paired' else (r['seed']==42 and (r['family']==family or (family=='all' and r['family']!='diagnostic'))))]
    ref=[r for r in sub if r['arm']=='A']
    for arm in ['A','B','fit','fitmask']+(['Amask'] if family=='paired' else []):
        here=[r for r in sub if r['arm']==arm]
        assert [(x['case'],x['seed']) for x in ref]==[(x['case'],x['seed']) for x in here]
        r=dict(family=family,arm=arm,n=len(here),**{k:avg(here,k) for k in ('mesh_f','raw_loo','raw_gt_iou','hole_mae','unsupported','chroma_only_loo')},
            **{k+'_wins':sum(x[k]>a[k] for x,a in zip(here,ref)) for k in ('mesh_f','raw_loo','raw_gt_iou')})
        summary.append(r)
        print(family,arm,*(round(r[k],4) for k in ['mesh_f','raw_loo','raw_gt_iou','hole_mae']),r['mesh_f_wins'],r['raw_loo_wins'])
table('summary.csv',summary)
print(len(rows),'records',len(perview),'views')
