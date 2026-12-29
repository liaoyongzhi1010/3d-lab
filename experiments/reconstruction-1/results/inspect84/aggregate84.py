"""Rebuild the matched comparison of complete front ends. No GT is read by front84 or gen84."""
from pathlib import Path as P
import numpy as np, csv, hashlib,json,sys
from PIL import Image
def load(f): return json.loads(P(f).read_text())
def sha(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def rows(f):
    with open(f,encoding="utf-8-sig") as h:return list(csv.DictReader(h))
def save(f,d):
    with open(f,'w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(d[0]));w.writeheader();w.writerows(d)
def freeze():
    target=P('reference');target.mkdir(exist_ok=True)
    for st in ('rgb','geo'):
        for tp in ('pairs','stats'):
            f=st+'-'+tp+'.csv'
            x=[r for r in rows('../inspect83/'+f) if r['arm'] in ['A','F'] and r.get('reference','A')=='A']
            if tp=='pairs':
                assert len(x)==156
                for r in x:
                    k=r['key'];a=r['arm']
                    assert sha(f'../inspect83/compare/{k}/{a}.png')==r['source']
                    if st=='geo':
                        d=P('../inspect83/geo/'+k+'-A') if a=='A' else P('../inspect80/geo/'+k)
                        g=load(d/'record.json');s=load(d/'scores.json')
                        assert g['source']==r['source'] and g['ply']==r['ply'] and s['record']==sha(d/'record.json')
                        assert [sha(d/f'N{j}.png') for j in range(1,7)]==g['render']
                        for v in ('iou','psnr','lpips','union_psnr'):assert abs(float(r[v])-np.mean([a[v] for a in s['views']]))<1e-7
            save(target/f,x)
    for p in ('summary','paired','pairs'):
        save(target/('backend-'+p+'.csv'), rows('../inspect80/'+p+'.csv'))
    x=[]
    for item in load('plan.json'):
        i=item['id'];n=item['seed'];k=f'{i}-{n}';b=P('../inspect65')
        u=load(b/'runs'/k/'score_F.json')
        assert u['sha']==sha(b/'runs'/k/'F.png')==item['F'][1]
        assert u['gt']==sha(b/'bases'/i/'GT.png')==sha(P('../inspect83/compare')/k/'GT.png')
        d=P('../inspect80/geo')/k
        g=load(d/'record.json');q=load(d/'scores.json')
        assert g['source']==u['sha']
        x.append(dict(key=k,gt=u['gt'],rgb=u['sha'],score=u['avg'],geo_gt=q['gt'],geo_mask=q['gtmask'],angles=g['angles'],geo=g['script'],adapter=g['adapter'],scorer=q['script']))
    (target/'matched.json').write_text(json.dumps(x,indent=1))
def summarize(result,metrics,arms,stem,scopes=('all','GSO','synthetic')):
    rng=np.random.default_rng(8412);report=[]
    for scope in scopes:
        d={(r['id'],r['arm']):r for r in result if scope in ('all',r['group'])}
        ids=sorted({i for i,a in d})
        for k in metrics:
            vals={a:np.array([float(d[i,a][k]) for i in ids]) for a in arms}
            for a in arms[:-1]:
                diff=vals['F']-vals[a]
                samples=rng.choice(diff,size=(20000,len(diff)),replace=True).mean(1)
                lo,hi=np.quantile(samples,[.025,.975])
                win=diff*(1 if k in ['iou','depth_iou','hit05','rgb_iou','geo_iou','geo_psnr','geo_union_psnr','overlap'] else -1)
                report.append(dict(scope=scope,n=len(ids),metric=k,other=a,other_mean=vals[a].mean(),tgs_mean=vals['F'].mean(),delta_F_minus_other=diff.mean(),lo=lo,hi=hi,F_wins=int((win>1e-9).sum()),ties=int((abs(win)<=1e-9).sum())))
    save(stem+'-pairs.csv',result);save(stem+'-stats.csv',report)
    for k in metrics:
        q=[r for r in report if r['scope']=='all' and r['metric']==k]
        print(stem,k,*[round(r['other_mean'],5) for r in q],round(q[0]['tgs_mean'],5),[r['F_wins'] for r in q])
def inspect(item,a,geo=True):
    i,n=item['id'],item['seed'];k=f'{i}-{n}';tag=k+'-'+a
    d=P('runs')/tag;m=load(d/'meta.json');q=load(P('scored')/tag/'metrics.json')
    cond=P('prior')/i/({'SI':'si','TR':'tre','FL':'flat'}[a]+'.png')
    assert m['rgb']==q['sha']==sha(d/'rgb.png') and m['depth']==sha(cond)
    assert m['reference']==item['reference'] and m['tgs_depth']==item['depth']
    assert (m['id'],m['arm'],m['seed'],m['strength'],m['cfg'],m['steps'])==(i,a,n,.75,4,36)
    assert (q['id'],q['arm'],q['seed'])==(i,a,n)
    assert m['script']==sha('gen84.py') and len(q['views'])==6
    assert all(abs(v-np.mean([x[j] for x in q['views']]))<1e-7 for j,v in q['avg'].items())
    if a=='FL':
        x=np.array(Image.open(cond).convert('RGBA')).reshape(3,320,2,320,4).transpose(0,2,1,3,4).reshape(6,320,320,4)
        assert all(np.ptp(t[t[...,3]>0,:3])==0 for t in x)
        return q
    base=refs[k];assert q['gt']==base['gt'] and m['depth']==audit[i,a]['control']
    if not geo:return q,None
    d=P('geo')/tag;g=load(d/'record.json');s=load(d/'scores.json')
    assert g['source']==q['sha'] and [sha(d/f'N{j}.png') for j in range(1,7)]==g['render']
    assert s['record']==sha(d/'record.json') and len(s['views'])==6
    assert g['script']==base['geo'] and g['adapter']==base['adapter'] and s['script']==base['scorer']
    assert g['angles']==base['angles'] and s['gt']==base['geo_gt'] and s['gtmask']==base['geo_mask']
    return q,dict(ply=g['ply'],**{v:float(np.mean([u[v] for u in s['views']])) for v in ('lpips','iou','psnr','union_psnr')})
def tables(stage):
    global refs,audit
    plan=load('plan.json');refs={r['key']:r for r in load('reference/matched.json')}
    audit={(r['id'],r['arm']):r for r in rows('depth-audit.csv')}
    depth={(r['id'],r['arm']):r for r in rows('depth-objects.csv')}
    rb={(r['key'],r['arm']):r for r in rows('reference/rgb-pairs.csv')}
    gb={(r['key'],r['arm']):r for r in rows('reference/geo-pairs.csv')}
    if stage=='flat':
        z=[];order={(v['id'],v['arm']):v for v in rows('ablation/order.csv')}
        for it in load('flat-plan.json'):
            i=it['id'];k=f"{i}-{it['seed']}";q=inspect(it,'FL')
            f=order[i,'F'];assert q['gt']==f['gt_sha256'] and f['rgb_sha256']==rb[k,'F']['source']
            assert abs(float(f['lpips'])-float(rb[k,'F']['lpips']))<1e-5
            for a,v in (('FL',q['avg']),('F',f)):
                z.append(dict(key=k,id=i,group=rb[k,'F']['group'],arm=a,**{k:float(v[k]) for k in ['met3r','lpips','iou','overlap']}))
        summarize(z,['met3r','lpips','iou'],['FL','F'],'flat',('all',))
        return
    z=[]
    for t in plan:
        i=t['id'];k=f"{i}-{t['seed']}";f=rb[k,'F']
        assert refs[k]['rgb']==f['source']==t['F'][1] and audit[i,'F']['control']==t['depth']
        for a in ('SI','TR','F'):
            q=depth[i,a]
            row=dict(key=k,id=i,seed=t['seed'],group=f['group'],label=f['label'],arm=a,depth_iou=q['iou'],mae_shared=q['mae_shared'],mae_overlap=q['mae_overlap'],common_frac=q['common_frac'],hit05=q['hit05'])
            if stage!='depth':
                if a=='F':
                    rgb=f;g=gb[k,'F']
                    assert all(abs(float(f[u])-refs[k]['score'][u])<1e-6 for u in ('met3r','lpips','iou'))
                else:
                    r,g=inspect(t,a,stage=='full');rgb=r['avg']
                row.update(met3r=rgb['met3r'],rgb_lpips=rgb['lpips'],rgb_iou=rgb['iou'],overlap=rgb['overlap'],source=f['source'] if a=='F' else r['sha'])
                if stage=='full':
                    row.update(geo_lpips=g['lpips'],geo_iou=g['iou'],geo_psnr=g['psnr'],geo_union_psnr=g['union_psnr'],ply=g['ply'])
            z.append(row)
    assert len(z)==78
    metrics=[v for v in list(z[0])[6:] if v not in ('common_frac','source','ply','overlap')]
    summarize(z,metrics,['SI','TR','F'],'frontend' if stage=='full' else 'front-'+stage)
if __name__=='__main__':
    for mode in sys.argv[1:] or ['full','flat']:
        if mode=='freeze':freeze()
        else:tables(mode)
