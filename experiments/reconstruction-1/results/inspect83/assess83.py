"""Local audit of the pre-existing rear-view regions, independent of sampling."""
import numpy as np, csv, json,hashlib,sys,os
from PIL import Image
from pathlib import Path
root=Path(__file__).resolve().parent
archive=Path(os.getenv('CH3_ARCHIVE',root.parent/'inspect69/archive'))
base=Path(os.getenv('CH3_BASELINE',root.parent/'inspect77'))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,rows):
    if not rows:return
    with (root/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        a=csv.DictWriter(f,fieldnames=rows[0]);a.writeheader();a.writerows(rows)
def grid(p):
    t=np.asarray(Image.open(p).convert("L"))
    assert t.shape==(960,640)
    return t.reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,320,320)
def inspect_cases():
    records=read(root/'regions.json');rows=[];audit=[]
    for r in read(base/'plan.json'):
        i=r['id'];n=r['seed'];key=f'{i}-{n}'
        dirs=sorted((root/'runs').glob(key+'-*/meta.json'))
        if not dirs:continue
        files={k:archive/r[k][0] for k in 'AF'}
        files['GT']=archive/'inspect65/bases'/i/'GT.png'
        for a in 'AF':assert sha(files[a])==r[a][1]
        end=set()
        for f in dirs:
            m=read(f)
            p=f.parent/'rgb.png'
            assert m['reference']==r['reference'] and m['depth']==r['depth'] and m['rgb']==sha(p)
            if m['arm'] in ('H','M','S','C','A'):
                files[m['arm']]=p
                continue
            end.add((m['cuda_before'],m['cuda_after']))
            if m['arm']!='F':files[m['arm']]=p
            audit.append(dict(key=key,arm=m['arm'],rgb=m['rgb'],ref=m['reference'],depth=m['depth'],rng_before=m['cuda_before'],rng_after=m['cuda_after'],seconds=m['seconds'],peak_mib=m['peak_mib'],mae_F=m['mae_F']))
        assert len(end)<=1
        if i not in ('H05','H01','H19','H14','H15'):continue
        for a,path in files.items():
            x=grid(path);gt=grid(files['GT'])
            for v,roi in records[i]['query'].items():
                vi=int(v)-1
                u,w,b,h=roi
                clip=x[vi,w:w+h,u:u+b];y=gt[vi,w:w+h,u:u+b]
                d=dict(key=key,id=i,seed=n,arm=a,view=int(v),roi=','.join(map(str,roi)))
                d.update({f'dark{t}':float((clip<t).mean()*100) for t in [50,60,70]})
                d['gray_mae_gt']=float(abs(clip.astype(float)-y).mean())
                d['top150_dark60']=int((x[vi,:150]<60).sum())
                rows.append(d)
            if i=='H05' and '--silent' not in sys.argv:
                print(key,a,'front V2 px',int((x[1,:150]<60).sum()),'rear V4,V5 px',*(int((x[j,:150]<60).sum()) for j in (3,4)), 'ROIs',*(round(q['dark60'],2) for q in rows[-2:]))
    table('areas',rows);table('audit',audit)
if __name__=='__main__':inspect_cases()
