"""Read-only geometry evaluation, executed separately from prediction. Run from inspect84."""
from pathlib import Path
import hashlib,csv,json,sys
import numpy as np
from PIL import Image

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(name,rows):
    with open('depth-'+name+'.csv','w',encoding='utf-8-sig') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mask_png(p):
    x=np.array(Image.open(p).convert('RGBA'))[...,3]
    return x.reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,320,320)>0
def check(t):
    i=t['id'];d=Path('prior')/i;b=Path('../inspect70/data')/i
    info=read(Path('../inspect69/conditions')/i/'meta.json')
    assert info['reference']==t['reference'] and sha(d/'input.png')==info['input']
    p=Path('/home/3d-lab')/info['gt_source']
    if not p.exists():p=Path('../inspect57/gen')/i/'truth.npz'
    assert sha(p)==info['gt']
    with np.load(p,allow_pickle=False) as a:
        if 'gt' in a: gt=a['gt'];mask=gt>0
        else: gt=a['depth'];mask=a['mask'].astype(bool)
    assert gt.shape==mask.shape==(6,320,320)
    sources={'F':b/'F-rays.npz','SI':d/'si.npz','TR':d/'tre.npz'}
    assert sha(b/'F.png')==t['depth']
    common=mask.copy();maps={};audit=[]
    for m,f in sources.items():
        with np.load(f,allow_pickle=False) as a:
            z=a['depth'].astype('d')
            ok=(a['alpha']>.5) if m=='F' else a['mask'].astype(bool)
        png=b/'F.png' if m=='F' else f.with_suffix('.png')
        assert z.shape==ok.shape==mask.shape and np.all(mask_png(png)==ok),(i,m,z.shape,ok.shape)
        assert np.isfinite(z[ok]).all() and (z[ok]>0).all(),(i,m)
        common&=ok;maps[m]=(z,ok)
        audit.append(dict(id=i,arm=m,reference=t['reference'],input=info['input'],gt=info['gt'],zbuf=sha(f),control=sha(png)))
    rows=[]
    for m,(z,ok) in maps.items():
        for j,(gg,zz,mm,pp,cc) in enumerate(zip(gt,z,mask,ok,common)):
            overlap=mm&pp;union=mm|pp
            assert cc.any() and overlap.any(),(i,j,m)
            rows.append(dict(id=i,arm=m,view=j+1,gt_pixels=int(mm.sum()),pred_pixels=int(pp.sum()),common_pixels=int(cc.sum()),common_frac=cc.sum()/mm.sum(),iou=overlap.sum()/union.sum(),mae_shared=np.abs(zz[cc]-gg[cc]).mean(),mae_overlap=np.abs(zz[overlap]-gg[overlap]).mean(),hit05=(np.abs(zz[overlap]-gg[overlap])<=.05).sum()/union.sum()))
    return rows,audit

if __name__=='__main__':
    plan=read(Path('plan.json'));rows=[];manifest=[];objects=[]
    for t in plan:
        if '--partial' in sys.argv and not (Path('prior')/t['id']/'tre.json').exists():continue
        v,h=check(t);rows+=v;manifest+=h
        for arm in ('SI','TR','F'):
            objects.append(dict(id=t['id'],arm=arm,**{k:float(np.mean([a[k] for a in v if a['arm']==arm])) for k in list(v[0])[6:]}))
    for arm in ('SI','TR','F'):
        print(len(objects)//3,arm,{k:round(float(np.mean([a[k] for a in objects if a['arm']==arm])),5) for k in list(objects[0])[2:]})
    if '--partial' not in sys.argv:
        assert len(objects)==78 and len(rows)==468
        save('views',rows);save('objects',objects);save('audit',manifest)
