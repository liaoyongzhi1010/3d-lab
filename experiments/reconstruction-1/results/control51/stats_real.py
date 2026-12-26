"""Validate provenance, freeze the archived screen, and keep real and rendered inputs separate."""
import csv,hashlib,json,statistics as st
from pathlib import Path
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(f,rows):
    with open(f+'.csv','w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
rows=[];views=[];avgs=[];sources=[]
for i,(name,seed,note,box) in rd(Path('selected.json')).items():
    d=Path('real')/i;g=i.startswith('g');group='GSO' if g else 'YCB'
    src=rd(d/'source.json')
    assert sha(d/'reference.png')==sha(d/'input.png')==src['reference_sha']==src['input_sha']==src['archive']['sha_input']
    assert (d/'GT.png').exists()==g
    sources.append(dict(group=group,id=i,name=name,seed=seed,object=src['object'],file=src['archive'].get('name',''),
        source=src['archive'].get('url','GSO'),input=src['input_sha'],note=note))
    for k in 'AFD':
        meta=rd(d/(k+'.json'));s=rd(d/('score_'+k+'.json'))
        assert s['id']==i and s['arm']==meta['arm']==k
        assert seed==s['seed']==meta['seed']==src['seed'] and meta['steps']==36
        assert meta['reference']==src['reference_sha'] and s['sha']==meta['rgb']==sha(d/(k+'.png'))
        assert s['gt']==(sha(d/'GT.png') if g else None)
        if k=='A':assert s['sha']==src['baseline']
        else:
            assert sha(d/'raw.png')==meta['depth'] and meta['base']==.75 and meta['cfg']==4
            if (d/'raw.npz').exists():assert sha(d/'raw.npz')==meta['weights']
        if k=='D':
            assert meta['code']==sha(Path('generate.py'))
            if (d/'maps.npz').exists():assert sha(d/'maps.npz')==meta['maps']
        assert [v['v'] for v in s['views']]==list(range(1,7))
        for m in ('met3r','overlap','lpips'):
            if m=='lpips' and not g:assert m not in s['avg']
            else:assert abs(st.mean(r[m] for r in s['views'])-s['avg'][m])<1e-6
        head=dict(group=group,id=i,name=name,seed=seed,arm=k)
        def line(row):return dict(**head,met3r=row['met3r'],lpips=row.get('lpips'),overlap=row['overlap'])
        rows.append(line(s['avg']))
        views.extend(dict(**line(v),v=v['v']) for v in s['views'])
for group in ['YCB','GSO']:
    for k in 'AFD':
        a=[r for r in rows if r['group']==group and r['arm']==k]
        assert len(a)==4
        avgs.append(dict(group=group,n=len(a),arm=k,met3r=st.mean(x['met3r'] for x in a),
            lpips=st.mean(x['lpips'] for x in a) if group=='GSO' else None,overlap=st.mean(x['overlap'] for x in a)))
        print(avgs[-1])
for n,x in [('sources',sources),('real_scores',rows),('real_views',views),('real_summary',avgs)]:table(n,x)
