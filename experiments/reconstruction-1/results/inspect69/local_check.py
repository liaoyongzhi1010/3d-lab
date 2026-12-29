"""CPU cross-check of 6-view support. Uses matched masks and existing nominal camera geometry; never used to generate views."""
import csv,sys,json,subprocess as sp,tempfile,hashlib
import numpy as np
from pathlib import Path
from PIL import Image
from panels import raw,plan,home
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def loadsplit(path):
    with Image.open(path) as im:a=np.asarray(im.convert('RGB'))
    return a.reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
folder=home/'data'
folder.mkdir(exist_ok=True)
p=folder/'views.csv'
old={}
if p.exists():
    for row in csv.DictReader(p.open(encoding='utf-8-sig')):
        old.setdefault(row['sha'],[]).append(row)
def summarize(det,t,n,a,gt):
    i=t['id']
    file=raw(i,n,a) if a!='mask' else raw(i,n,'GT').with_name('gt-mask.png')
    if not file.exists() or not (a=='mask' or file.with_suffix('.json').exists()):return []
    hashcode=sha(file)
    if a!='mask':assert hashcode==json.loads(file.with_suffix('.json').read_text())['rgb']
    hit=old.get(hashcode,[])
    if len(hit)==6 and hit[0]['arm']==a and hit[0]['id']==i and int(hit[0]['seed'])==n:
        rows=hit
    else:
        im=loadsplit(file)
        pred=np.frombuffer(sp.check_output([str(det)],input=im.tobytes()),'u1').reshape(6,320,320)
        rows=[]
        for j in range(6):
            fg=pred[j]>0
            y,x=np.where(pred[j]==2)
            box='' if not len(x) else ','.join(map(str,[x.min(),y.min(),x.max()+1,y.max()+1]))
            rows.append(dict(id=i,label=t['label'],seed=n,arm=a,view=j+1,foreground=int(fg.sum()),unsupported=len(x),
                err3=len(x)/max(int(fg.sum()),1),iou=(fg & gt[j]).sum()/max(int((fg | gt[j]).sum()),1),
                bounds=box,sha=hashcode))
    score=file.parent/f'score_{a}.json'
    if a!='mask' and score.exists():
        val=json.loads(score.read_text())
        assert val['sha']==hashcode
        for data,v in zip(rows,val['views']):
            assert abs(float(data['err3'])-v['err3'])<1e-6 and abs(float(data['iou'])-v['iou'])<1e-6,(i,n,a,v['v'])
    return rows
def main():
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        det=Path(tmp)/'raycheck'
        sp.run(['c++','-std=c++17','-O3',str(home/'archive/inspect64/raycheck.cpp'),'-o',str(det)],check=True)
        for t in plan:
            gt=loadsplit(raw(t['id'],t['seed'],'GT').with_name('gt-mask.png'))[...,0]>0
            rows.extend(summarize(det,t,t['seed'],'mask',gt))
            for n in t['seeds']:
                for a in 'AFOD':rows.extend(summarize(det,t,n,a,gt))
    with p.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
    for a in ['mask','A','F','O','D']:
        part=[r for r in rows if r['arm']==a]
        if part:
            r=max(part,key=lambda x:float(x['err3']))
            print(a,len(part),'views','max',r['id'],r['seed'],r['view'],r['unsupported'],round(float(r['err3']),5))
if __name__=='__main__':main()
