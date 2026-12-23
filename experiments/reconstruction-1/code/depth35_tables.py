"""Aggregate all 8 x 6 views by camera and object. Verify the encoded depth alignment."""
from pathlib import Path
import csv,json,hashlib,sys,statistics as st
root=Path(sys.argv[1] if len(sys.argv)>1 else 'experiment-preview/depth35/raw')
dest=Path(sys.argv[2] if len(sys.argv)>2 else 'experiments/reconstruction-1/results/depth35')
names=['T10','T11','T12','W116','W117','W118','W101','W98']
tags=['raw','si','sida','sharp','tgs','tgsda','tre','treda','gt']
keys=['iou','z_abs','coverage','precision','hit','z_med','hole_mae']
def dump(name,rows):
    with (dest/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:(round(v,7) if isinstance(v,float) else v) for k,v in r.items()})
def avg(data):return {k:st.mean(x[k] for x in data) for k in keys}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def png(p,w,h):
    a=p.read_bytes();assert a[:4]==b'\x89PNG' and int.from_bytes(a[16:20],'big')==w and int.from_bytes(a[20:24],'big')==h,p
views=[];cases=[];summary=[]
for c in names:
    d=root/c;log=json.loads((d/'scores.json').read_text())
    for tag in tags:
        pack=d/('GTdepth.png' if tag=='gt' else tag+'.png')
        png(pack,640,960)
        if tag=='gt':assert pack.read_bytes()[25]==6 and sha(pack)!=sha(d/'GT.png')
        if tag not in ('raw','gt'):
            meta=json.loads((d/(tag+'.json')).read_text())
            assert meta['input_sha256']==sha(d/'input.png')
            assert [p[0] for p in meta['angles']]==[30,90,150,210,270,330]
        rows=log[tag]
        assert len(rows)==6
        for i,r in enumerate(rows,1):
            tile=d/'tiles'/tag/f'V{i}.png';png(tile,320,320)
            r['hole_mae']=abs(r['holes']-r['gt_holes'])
            views.append(dict(case=c,method=tag,**r,sha256=sha(tile)))
        cases.append(dict(case=c,method=tag,**avg(rows),sha256=sha(pack)))
for group,ids in [('all',names),('stool',names[:3]),('chair',names[3:7]),('posts',names[7:])]:
    for tag in tags:
        sub=[r for r in cases if r['case'] in ids and r['method']==tag]
        ref=[r for r in cases if r['case'] in ids and r['method']=='si']
        info=dict(sample=group,method=tag,n=len(sub),**avg(sub),iou_wins_si=sum(a['iou']>b['iou'] for a,b in zip(sub,ref)),z_wins_si=sum(a['z_abs']<b['z_abs'] for a,b in zip(sub,ref)))
        summary.append(info)
        if group=='all' or tag in ('si','tgs','tre'):
            print(group,tag,*[round(info[k],4) for k in keys],info['iou_wins_si'],info['z_wins_si'])
assert len(views)==432
dump('views.csv',views);dump('cases.csv',cases);dump('summary.csv',summary)
