"""Build an offline, server-free viewer from the signed experimental outputs."""
import csv,json,sys
from pathlib import Path
def rows(n):return list(csv.DictReader(open(n+'.csv')))
def rd(f):return json.loads(Path(f).read_text())
add=rd('supplement/pool.json')
routes={(r['id'],r['seed']):r for r in rows('contrast/routes')}
pairs=[]
for r in rows('pairs')+[r for r in routes.values() if r['origin']=='fresh']:
    if r.get('group')=='previous':continue
    i,n=r['id'],r['seed'];root='supplement/' if i in add else ''
    p=root+'data/'+i+'/';u=root+'runs/'+i+'-'+n+'/'
    images=[p+'input.png',p+'raw.png',(p if n=='42' else u)+'A.png',u+'F.png',u+'K.png',p+'GT.png',u+'gate.png']
    flow=routes[i,n]
    arms='AFK'
    if n=='5903':
        u='contrast/'+u
        images=[p+'input.png',p+'raw.png',u+'A.png',u+'F.png',u+flow['route']+'.png',p+'GT.png',u+'gate.png']
        arms='AFR'
    links=images+['figures/trial-'+i+'-'+n+'.png']
    for f in links:assert Path(f).is_file(),f
    pairs.append(dict(id=i,seed=n,active=int(flow['active']),name=r['name'],links=links,values=[[float(r[k+'_'+a]) for k in ['met3r','lpips','iou']] for a in arms]))
labels={'screen':'首轮筛查','repeat':'预选复测','add':'追加观察','anchor_new':'旧例追加种子','anchor_all':'旧例五个种子'}
table=[]
for r in rows('summary'):
    table.append('<tr><td>'+labels[r['group']]+'</td><td>'+r['objects']+'</td><td>'+r['pairs']+'</td>'+''.join('<td>%.5f → %.5f</td>'%(float(r[k+'_F']),float(r[k+'_K'])) for k in ['met3r','lpips'])+'<td>'+r['both']+' / '+r['pairs']+'</td></tr>')
pairs.sort(key=lambda r:(0 if r['id']=='N26' else 1 if r['id']=='H17' else 2,r['id'],0 if r['id']=='N26' and r['seed']=='2026' else int(r['seed'])))
html=Path('viewer.html.in').read_text().replace('__ROWS__',json.dumps(pairs,ensure_ascii=False)).replace('__BOXES__',json.dumps(rd('boxes.json'))).replace('__TABLE__',''.join(table))
Path('index.html').write_text(html)
