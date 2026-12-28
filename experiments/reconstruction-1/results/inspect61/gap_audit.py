"""Held-out evaluation of suspected depth overfill. Never imported during generation."""
from tables import *
import numpy as np,cv2
from PIL import Image
cv2.setNumThreads(1)
def split(x):return np.asarray(x).reshape(3,320,2,320,-1).transpose(0,2,1,3,4).reshape(6,320,320,-1)
def masks(i,info):
    dst=root/'truth'/i/'masks.npz'
    if not dst.is_file():
        from pipeline import LAB,cameras
        p=LAB/'datasets/pilot-v1'/info.get('split','evaluation')/info['object']
        if info['collection']=='synthetic':
            rgb=split(Image.open(root/'truth'/i/'GT.png').convert('RGB'))
            m=(rgb!=rgb[0,0,0]).any(-1)
            assert not m[:,0,:].any() and m.any()
            if (p/'eval_rgb.npy').exists():assert np.array_equal(rgb,np.load(p/'eval_rgb.npy'))
            np.savez_compressed(dst,truth=m)
            return m
        assert i in ['g06','g07','g08'] or sha(p/'input.png')==info['input_sha']
        with np.load(p/'gt.npz') as f:
            a,k=cameras()
            assert np.allclose(f['view'],a) and np.allclose(f['K'],k)
            m=f['mask'].astype(bool)
            assert m.shape==(6,320,320)
            np.savez_compressed(dst,truth=m)
    return np.load(dst)['truth']
def run():
    tab.mkdir(exist_ok=True)
    records=[];store={}
    for b,i,s in wanted():
        src=root/'data'/i;d=root/'runs'/f'{i}-{s}';info=get(src/'source.json')
        if info['collection']=='YCB':continue
        if i not in store:store[i]=masks(i,info)
        m=store[i]
        g=split(Image.open(src/'raw.png').convert('RGBA'))[...,3]>127
        j,k=[np.load(d/(tag+'gate.npz'))['gaps'].astype(bool) for tag in ('J-','')]
        assert not (k&~j).any() and not (j&~g).any()
        for v in range(6):
            for radius in [0,2,4]:
                t=cv2.dilate(m[v].astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))>0
                r=dict(collection=info['collection'],id=i,seed=s,view=v+1,tol=radius)
                for name,a in zip(['depth','J','K','rejected'],[g,j,k,j&~k]):
                    r[name]=int(a[v].sum())
                    r[name+'_bg']=int((a[v]&~t).sum())
                records.append(r)
    assert len(records)==540
    put('gap_views.csv',records)
    results=[]
    for group in ['GSO','synthetic',*sorted(store)]:
        groupdata=[t for t in records if group in (t['collection'],t['id'])]
        for radius in [0,2,4]:
            block=[t for t in groupdata if t['tol']==radius]
            row=dict(group=group,tol=radius,objects=len({t['id'] for t in block}))
            for method in ['depth','J','K','rejected']:
                n,bg=[sum(t[key] for t in block) for key in (method,method+'_bg')]
                row.update({method:n,method+'_bg':bg,method+'_ratio':bg/n if n else None})
            results.append(row)
            if group in ['GSO','synthetic']:print(group,radius,[(p,round(row[p+'_ratio'] or 0,4)) for p in ['depth','J','K','rejected']])
    put('gap_summary.csv',results)
if __name__=='__main__':run()
