"""Training-free diagnostic of repeated local appearance on opposite surfaces.
Reads only six F images, input pose visibility and U2Net masks. No labels, GT, seeds as features or boxes.
"""
from pathlib import Path
import numpy as np,cv2,time,hashlib,json,sys
from PIL import Image
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def stack(a):return np.concatenate([np.concatenate(a[i:i+2],1) for i in (0,2,4)],0)
def disk(r):return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def patches(im,mask,state,v):
    # Same feature detector for both polarities and all hues.
    D=max(cv2.boundingRect(mask)[2:])
    r=max(5,round(.077*D));k=disk(r)
    smooth=cv2.GaussianBlur(im,(3,3),.7)
    # Extract positive and negative extrema independently to avoid merging adjacent features.
    light=cv2.cvtColor(smooth,cv2.COLOR_RGB2GRAY)
    res=[]
    for op in (cv2.MORPH_BLACKHAT,cv2.MORPH_TOPHAT):
      signal=cv2.morphologyEx(light,op,k)
      ids=((signal>=45)&(mask>0)).astype('uint8')
      count,cc,st,_=cv2.connectedComponentsWithStats(ids)
      for j,(x,y,w,h,n) in enumerate(st[1:],1):
        if n<max(8,D*D*.00035) or max(w,h)>r*2.6 or n>mask.sum()*.055:continue
        ys=slice(max(y-8,0),y+h+8);xs=slice(max(x-8,0),x+w+8)
        zone=cc[ys,xs]==j;u=zone.astype('uint8')
        surround=(cv2.dilate(u,disk(5))>0)&(cv2.dilate(u,disk(2))==0)&(cc[ys,xs]==0)
        ring=surround&(mask[ys,xs]>0)
        if ring.sum()<max(10,.45*surround.sum()):continue
        a=im[ys,xs];outer=a[ring].astype(float)
        core=np.median(a[zone],0);ctx=np.median(outer,0)
        stable=float(np.mean(np.linalg.norm(outer-ctx,axis=1)<55))
        if stable<.55 or np.linalg.norm(core-ctx)<75:continue
        z=state[ys,xs][zone]
        occ=float(np.mean(z==-1));vis=float(np.mean(z==1))
        res.append(dict(view=v,xywh=list(map(int,[x,y,w,h])),pixels=int(n),core=core.tolist(),context=ctx.tolist(),
            uniform=stable,occ=occ,vis=vis,area=(ys,xs,u)))
    return res
def compatible(a,b):
    # The anchor must have direct support in a distinct view; negligible visibility on the hidden copy.
    if b['occ']>.25 or max(a['pixels'],b['pixels'])>5*min(a['pixels'],b['pixels']):return False
    if b['vis']<.2:return False
    def d(k):return np.linalg.norm(np.asarray(a[k])-np.asarray(b[k]))
    return bool(d('core')<77 and d('context')<74)
def process(row,arms):
    i,n=row['id'],row['seed'];tag=i+'-'+str(n)
    start=time.monotonic()
    src=ROOT.parent/row['F'][0]
    base=ROOT.parent/'inspect77/fields'/tag
    maskfile=base/'F-masks.png'
    m=read(base/'F-input.json')
    assert m['mask']==sha(maskfile) and m['source']==row['F'][1]==sha(src)
    path=ROOT/'geometry'/(i+'-40.npz')
    g=read(path.with_name(i+'.json'))
    assert g['depth']==row['depth'] and g['reference']==row['reference']
    state=np.load(path)['state'][:,6].reshape(6,40,40).repeat(8,1).repeat(8,2)
    frames=np.array(Image.open(src).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
    masks=(np.stack(np.split(np.array(Image.open(maskfile).convert('L')),6,1))>127).astype('uint8')
    pts=[p for vi,(im,ma,st) in enumerate(zip(frames,masks,state)) for p in patches(im,ma,st,vi)]
    for j,p in enumerate(pts):
        p['hidden']=bool(p['occ']>=.20 and p['occ']>=3*p['vis'])
        p['anchors']=[k for k,q in enumerate(pts) if compatible(p,q)]
        # Estimate the direction in which this appearance is supported. Opposite half-orbit only.
        support=sorted(set(pts[k]['view'] for k in p['anchors']))
        direction=np.exp(1j*np.pi/3*(np.array(support)-p['view'])).sum()
        p['opposite']=bool(len(support)>=2 and direction.real < -.001 and abs(direction)>=.5*len(support))
    for arm in arms:
        d=ROOT/'runs'/(tag+'-'+arm)
        d.mkdir(parents=True,exist_ok=True)
        mx=np.zeros_like(masks);hits=[]
        for j,p in enumerate(pts):
            if not p['hidden']:continue
            if arm!='H' and not p['anchors']:continue
            if arm=='S' and not p['opposite']:continue
            hits.append(j)
            ys,xs,u=p['area'];mx[p['view'],ys,xs]|=u
        new=[];outm=[]
        for f,ma,mask in zip(frames,masks,mx):
            if mask.any():
                mask=cv2.dilate(mask,disk(2))*ma
                # Fit a local smooth material from the visible ring. No sampling at adjacent object edges.
                changed=f.copy()
                nn,lab,_,_=cv2.connectedComponentsWithStats(mask)
                for idx in range(1,nn):
                    hole=(lab==idx).astype('uint8')
                    band=(cv2.dilate(hole,disk(4))>0)&(mask==0)&(ma>0)
                    col=f[band].astype(float)
                    if len(col)<8:continue
                    keep=np.linalg.norm(col-np.median(col,axis=0),axis=1)<55
                    if keep.sum()<8:continue
                    y,x=np.where(band)
                    V=np.c_[x,y,np.ones(len(y))]
                    coeff=np.linalg.lstsq(V[keep],col[keep],rcond=None)[0]
                    y,x=np.where(hole)
                    newcolor=np.c_[x,y,np.ones(len(y))]@coeff
                    changed[y,x]=np.rint(newcolor.clip(0,255)).astype('uint8')
            else:changed=f
            assert np.array_equal(changed[mask==0],f[mask==0])
            new.append(changed);outm.append(mask)
        Image.fromarray(stack(new)).save(d/'rgb.png')
        Image.fromarray(stack(outm)*255).save(d/'change.png')
        meta=dict(id=i,seed=n,arm=arm,depth=row['depth'],reference=row['reference'],source_rgb=row['F'][1],mask=m['mask'],geometry=sha(path),steps=36,strength=.75,
            rgb=sha(d/'rgb.png'),modified=sha(d/'change.png'),pixels=int(np.sum(outm)),regions=hits,details=[{k:v for k,v in p.items() if k!='area'} for p in pts],
            script=sha(__file__),opencv=cv2.__version__,seconds=time.monotonic()-start)
        tmp=d/'tmp.json';tmp.write_text(json.dumps(meta,indent=1,allow_nan=False));tmp.replace(d/'meta.json')
        print('SURFACE',tag,arm,len(pts),len(hits),meta['pixels'],[int(a.sum()) for a in outm],flush=True)
if __name__=='__main__':
    arms=sys.argv[1];assert set(arms)<=set('MHS')
    rows=read(ROOT.parent/'inspect77/plan.json')
    for row in rows:
        k=row['id']+'-'+str(row['seed'])
        if len(sys.argv)==2 or k in sys.argv[2:]:process(row,arms)
