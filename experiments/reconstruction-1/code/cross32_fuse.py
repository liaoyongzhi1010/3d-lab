"""Two common-volume controls. No target, category, mesh, label or per-object tuning."""
import numpy as np
import torch,cv2,json,sys,time
from PIL import Image
from cross32 import case,IDS,sha
from pipeline import cameras,encode
from conflicts import from_rgb,expand
from four_fuse import lattice,render,fit
cv2.setNumThreads(1)
def image_votes(m,pix):
    masks=torch.as_tensor(m,device='cuda')
    count=torch.zeros(pix.shape[1],device='cuda',dtype=torch.int16)
    for p,a in zip(pix,masks):
        count+=torch.cat([a.ravel(),a.new_zeros(1)])[p]
    return count
def source_rays(xyz,img,slack):
    m=np.asarray(Image.open(img).getchannel('A'))>127
    assert m.shape==(640,640)
    m=expand(torch.as_tensor(m[None],device='cuda'),slack)[0]
    x,y,z=xyz.T
    f=2.*float(cameras()[1][0,0,0])
    u,v=(320+f*y/(2-x)).floor().long(),(320-f*z/(2-x)).floor().long()
    return (u>=0)&(v>=0)&(u<640)&(v<640)&m[v.clamp(0,639),u.clamp(0,639)]
def save(d,arm,depth):
    b=d/('depth_'+arm)
    dst=b/'r18';dst.mkdir(exist_ok=True,parents=True)
    m=depth<8
    assert m.any((1,2)).all() and np.isfinite(depth).all()
    z=np.where(m,depth,0.).astype('f')
    np.savez_compressed(dst/'geometry.npz',depth=z,mask=m)
    encode(z,m).save(d/(arm+'depth.png'))
    (b/'reference.png').write_bytes((d/'reference.png').read_bytes())
@torch.inference_mode()
def run(c,capture=None):
    img,d=case(c)
    for _ in range(240):
        if (d/'A.png').is_file():break
        time.sleep(2)
    assert sha(d/'A.png')==sha(d/'A/views.png')
    xyz,pix,views=lattice()
    m=from_rgb(d/'A/fusion48',20)
    wide=expand(torch.as_tensor(m,device='cuda'),2)
    votes=image_votes(wide,pix)
    anchor=source_rays(xyz,img,5)
    hard=anchor & (votes>=5)
    h=render(xyz[hard],pix[:,hard],views)
    if (h<8).sum((1,2)).min()<256:raise RuntimeError('empty visual hull '+c)
    if capture is None:save(d,'H',h)
    # Normalize all six SI projections with one fitted image scale around the principal point.
    with np.load(d/'r18/geometry.npz') as data:
        sm,sd=data['mask'],data['depth']
    scale=float(np.clip(np.median(np.sqrt(m.sum((1,2))/sm.sum((1,2)))),.65,1.45))
    affine=cv2.getRotationMatrix2D((159.5,159.5),0.,scale)
    def warp(v):
        return np.stack([cv2.warpAffine(x,affine,(320,320),flags=cv2.INTER_NEAREST) for x in v])
    sm=warp(sm.astype('uint8'))>0
    sd=warp(sd)
    overlap=(m&sm).sum((1,2))/(m|sm).sum((1,2))
    si=image_votes(expand(torch.as_tensor(sm,device='cuda'),1),pix)
    # Only allow a weak 4/6 proposal if at least five projected SI silhouettes support it.
    # Require some SI agreement for borderline 5/6 voxels. Preserve unanimous observations.
    candidate=anchor & ((votes==6)|((votes==5)&(si>=2))|((votes==4)&(si>=5)))
    pts,ids=xyz[candidate],pix[:,candidate]
    veto=torch.zeros(len(pts),device='cuda',dtype=torch.int16)
    for i,v in enumerate(views):
        if overlap[i]<.45 or (sm[i]&(h[i]<8)).sum()<150:continue
        a,b=fit(sd[i],h[i],sm[i])
        z=np.where(sm[i],sd[i]*a+b,0.).astype('f')
        wanted=torch.as_tensor(np.append(z.ravel(),np.float32(0)),device='cuda')
        veto+=((pts@v[2,:3]+v[2,3]) < wanted[ids[i]]-.04).short()
    keep=(veto<2)|(votes[candidate]==6)
    g=render(pts[keep],ids[:,keep],views)
    fallback=bool((g<8).sum((1,2)).min()<256)
    if fallback:g=h
    if capture is not None:
        for arm,z,cloud in [('H',h,xyz[hard]),('G',g,xyz[hard] if fallback else pts[keep])]:
            with np.load(d/('depth_'+arm)/'r18/geometry.npz') as r:
                assert np.array_equal(r['mask'],z<8) and np.allclose(r['depth'],np.where(z<8,z,0.))
            capture(c,arm,cloud.cpu().numpy())
        return
    save(d,'G',g)
    meta=dict(case=c,ref=sha(img),a=sha(d/'A.png'),si=sha(d/'SI.png'),scale=scale,overlap=overlap.tolist(),
              H=int(hard.sum()),G=int(keep.sum()),veto=int((~keep).sum()),fallback=fallback)
    (d/'fuse.json').write_text(json.dumps(meta,indent=2))
    print('FUSE',c,meta['H'],meta['G'],meta['veto'],fallback,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[1:] or IDS:run(c)
