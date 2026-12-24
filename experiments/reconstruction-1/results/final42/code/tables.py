"""Recheck saved evidence and regenerate the tables. Requires Python 3.9+ only."""
import json, csv, hashlib, struct, sys
from pathlib import Path
from statistics import mean, median
root=Path(__file__).resolve().parents[1]
review=json.loads((root/'review.json').read_text())
primary=list(review)
ids=primary+['H05s123','H05s2026','H14s123','H14s2026']
arms=['A','B','N','C','GT']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
    with (root/'tables'/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def average(a,q):return mean(v[q] for v in a)
def read(p):return json.loads(p.read_text())
if (root/'geometry').is_dir():
    for line in (root/'geometry.sha256').read_text().splitlines():
        expected,path=line.split('  ')
        assert digest(root/path)==expected,path
summ=[];cases=[];views=[];hands=[];geometry=[];effects=[];reviewed=[];traces=[];seeds=[]
scores={}
for i in ids:
    d=root/'raw'/i
    def js(k):return read(d/(k+'.json'))
    def img(k):return digest(d/(k+'.png'))
    info,fit,links,au=map(js,['source','fit','links','audit'])
    parent=info.get('parent',i)
    assert info['ID']==au['id']==i and info['seed']==au['seed']
    assert img('input')==info['input_sha']==fit['input']==links['input']==au['source']
    assert img('reference')==info['reference_sha']
    assert img('GT')==au['gt']==js('GT')['rgb']
    assert img('opt')==links['depth']==fit['opt']['condition_sha'] and img('raw')==fit['raw']['condition_sha']
    assert js('camera')['angles']==[[30,30],[90,-20],[150,30],[210,-20],[270,30],[330,-20]]
    assert max(links['render_mae'])<.0005 and links['alpha_mae']<.035
    if info.get('baseline'):assert info['baseline']==img('A')
    if parent!=i:
        for p in ['input.png','reference.png','raw.png','opt.png','opt-weight.png','GT.png','gt-mask.png']:
            assert digest(d/p)==digest(root/'raw'/parent/p)
    loc=root/'geometry'/parent
    if (root/'geometry').is_dir():
        assert digest(loc/'links.npz')==links['links']
        for tag in ['raw','opt']:
            assert digest(loc/('gs_'+tag+'.npz'))==fit[tag]['field_sha']
            assert (loc/(tag+'.npz')).is_file()
    c=js('C')
    assert c['links']==links['links'] and c['test']['constant_max']<1e-4 and c['test']['peer_signal']>1e-6
    assert len(c['exchange'])==36 and c['gain']==js('N')['gain'] and len(c['gain'])==36
    assert [e['index'] for e in c['exchange'] if e.get('modified',0)>0]==list(range(3,28))
    assert js('B')['scale']==.5
    short=dict(id=i,parent=parent,seed=info['seed'],group='primary' if i in primary else 'repeat')
    seeds.append(dict(**short,split=info['split'],object=info['object'],steps=36,input=img('input'),reference=img('reference'),GT=img('GT'),**{m:img(m) for m in 'ABNC'}))
    for j,row in enumerate(c['exchange']):
        traces.append(dict(**short,step=j,sigma=row['sigma'],control_gain=c['gain'][j],exchange_gain=row['gain'],rms=row.get('rms',0),modified=row.get('modified',0)))
    if i in primary:
        name,kind,a,res,vs=review[i]
        reviewed.append(dict(**short,name=name,category=kind,views=' '.join(map(str,vs)),unguided=a,result=res))
        geometry.append(dict(**short,**fit['calibration'],beta=fit['beta'],gaussians=links['gaussians'],entries=links['entries'],
            raw_iou=average(au['by_arm']['raw'],'iou'),opt_iou=average(au['by_arm']['opt'],'iou'),
            confidence=fit['opt']['confidence'],alpha_mae=links['alpha_mae'],**c['test']))
    for m in arms:
        if m!='GT':
            meta=js(m)
            assert meta['arm']==m and meta['steps']==36 and meta['seed']==info['seed'] and meta['reference']==img('reference')
            if m!='A':
                assert meta['input']==img('input') and meta['depth']==img('raw' if m=='B' else 'opt') and 'A6000' in meta['device']
        assert struct.unpack('>II',(d/(m+'.png')).read_bytes()[16:24])==(640,960)
        z=js('measure_'+m)
        assert z['sha']==img(m)==js(m)['rgb'] and z['gt']==img('GT') and z['key']==m and z['case']==i
        assert len(z['views'])==6 and len(au['by_arm'][m])==6
        for j,(v,h) in enumerate(zip(z['views'],au['by_arm'][m])):
            assert v['v']==h['v']==j+1 and v['next']==(j+1)%6+1 and 0<v['overlap']<=1
            views.append(dict(**short,method=m,**{key:v[key] for key in ('v','next','met3r','lpips','overlap')},
                visible=h.get('visible',''),attached=h.get('attached',''),covered=h.get('covered',''),pieces=h['pieces']))
        keys=['met3r','lpips','overlap']
        scored={key:average(z['views'],key) for key in keys}
        for key in keys:assert abs(scored[key]-z['means'][key])<1e-7
        scores[i,m]=scored
        cases.append(dict(**short,method=m,**scored))
        q=[h for h in au['by_arm'][m] if h.get('visible',0)>0]
        if q:
            per=[h['attached']/h['visible'] for h in q]
            hands.append(dict(**short,method=m,views=' '.join(str(h['v']) for h in q),pixels=sum(h['visible'] for h in q),
                coverage_pct=100*sum(h['attached'] for h in q)/sum(h['visible'] for h in q),
                disconnected_views=sum(h['pieces']>1 for h in q),visible_views=len(q),min_view_pct=100*min(per),max_view_pct=100*max(per)))
for group,sel in [('primary',primary),('synthetic',[i for i in primary if i not in ('X214','X206','X212')]),('GSO',['X214','X206','X212']),('H05_all_seeds',['H05','H05s123','H05s2026']),('H14_all_seeds',['H14','H14s123','H14s2026'])]:
    for m in arms:
        summ.append(dict(group=group,method=m,n=len(sel),**{k:mean(scores[i,m][k] for i in sel) for k in keys}))
    for a,b in [('A','B'),('B','N'),('N','C'),('B','C'),('A','C')]:
        row=dict(group=group,change=a+'→'+b,n=len(sel))
        for k in keys[:2]:
            ds=[scores[i,b][k]-scores[i,a][k] for i in sel]
            row[k+'_delta']=mean(ds)
            row[k+'_median_delta']=median(ds)
            row[k+'_wins']=sum(x<0 for x in ds)
        row['both_win']=sum(all(scores[i,b][k]<scores[i,a][k] for k in keys[:2]) for i in sel)
        effects.append(row)
for name,rows in [('summary',summ),('cases',cases),('views',views),('arms',hands),('geometry',geometry),('ablation',effects),('review',reviewed),('trace',traces),('seeds',seeds)]:
    save(name,rows)
print('Verified',len(ids),'matched inputs/seeds,',len(views),'view records incl. GT,',len(traces),'steps,',sum(q['modified']>0 for q in traces),'active')
print('Prior IoU',average(geometry,'raw_iou'),average(geometry,'opt_iou'),'accepted',sum(q['accepted'] for q in geometry))
for q in effects[:5]:print(q['change'],*[round(v,5) if isinstance(v,float) else v for v in list(q.values())[3:]])
