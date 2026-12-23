"""Confidence from Gaussian depth moments and source support. Optional furniture-specific fit."""
from depth35_core import *
from depth34_prior import stool,fit,points
from depth34_refine import grid
import cv2,shutil
D=F.parent/'tgs36'
def support(params,c):
    """Geometric error from source rays. Hidden Gaussians get intermediate confidence."""
    xyz,_,_,_=params
    v,k=ref_cam(640)
    z,a=raster(params,v,k,640)
    _,m=src(c)
    uvz=(xyz@v[0,:3,:3].T+v[0,:3,3])@k[0].T
    uv=(uvz[:,:2]/uvz[:,2:]).floor().long()
    u,y=uv.clamp(0,639).T
    inside=(uv==uv.clamp(0,639)).all(-1)&m[y,u]
    delta=uvz[:,2]-z[0,y,u]
    conf=.52+.48*torch.exp(-.5*(delta/.065)**2)*a[0,y,u]
    return torch.where(inside,conf,.12*torch.ones_like(conf))
def render(c,tag,params):
    d=D/c;x,q,s,o=params
    f=support(params,c)
    e,k=map(ft,cameras())
    out=[]
    for E,K in zip(e,k):
        z=x@E[2,:3]+E[2,3]
        features=torch.stack([z,z*z,f],1)
        m,alpha,_=rasterization(x.contiguous(),q.contiguous(),s.contiguous(),o.flatten().contiguous(),features,E[None],K[None],320,320,near_plane=.05,far_plane=10.)
        mean=m[0]/alpha[0].clamp_min(1e-6)
        sig=(mean[...,1]-mean[...,0].square()).clamp_min(0).sqrt()
        out.append(torch.stack([mean[...,0],alpha[0,...,0],sig,mean[...,2]],0))
    z,a,sig,source=torch.stack(out,1).cpu().numpy()
    m=a>.5
    if tag=='raw':
        with np.load(F/c/'tgs.npz') as prev:
            assert np.array_equal(m,prev['mask']) and np.max(abs(z[m]-prev['depth'][m]))<.002
            z=prev['depth']
        shutil.copyfile(F/c/'tgs.png',d/'raw.png')
    else:
        z=np.where(m,z,0)
        encode(z,m).save(d/(tag+'.png'))
    assert np.array_equal(np.array(encode(z,m)),np.array(Image.open(d/(tag+'.png'))))
    # Alpha saturation alone can be overconfident at overlapping surfaces.
    conf=a*np.exp(-sig/.105)*source
    weights=[]
    for mask,cf in zip(m,conf):
        halo=cv2.dilate(cf,np.ones((7,7),np.uint8))
        halo=cv2.GaussianBlur(halo,(0,0),2.4)
        edge=cv2.dilate(mask.astype('uint8'),np.ones((15,15),np.uint8))>0
        # Retain a modest background constraint to avoid new disconnected components.
        weights.append(np.where(edge,np.maximum(halo,cf),.34))
    w=np.clip(np.stack(weights),0,1)
    for stem,img in [('conf',conf),('weight',w)]:
        Image.fromarray(np.rint(grid(img)*255).clip(0,255).astype('uint8')).save(d/(tag+'-'+stem+'.png'))
    np.savez_compressed(d/(tag+'.npz'),depth=z,mask=m,alpha=a,sigma=sig,source=source,confidence=conf,weight=w)
    print(c,tag,'mean conf',round(float(conf[m].mean()),3),'area',m.sum((1,2)),flush=True)
def improve(c,p):
    """Class is supplied. Count, rotation and placement are NOT labels."""
    x,q,s,o=p;d=D/c
    if c.startswith('T'):
        a,b,r,info=stool(np.array(Image.open(X/c/'input.png')))
        keep=x[:,2]>a[:,2].mean()-.010
        a[:,2]+=.033
        radii=[r]*len(a)
    else:
        # Use the upper TGS cloud to initialize the source-only orientation fit.
        tmp=d/'layout-source.npz'
        np.savez_compressed(tmp,x=x.cpu().numpy(),op=o.cpu().numpy())
        a,b,radii,info=fit(X/c/'input.png',tmp)
        keep=x[:,2]<(info['seat_top']+.014)
    centers=ft(np.concatenate([points(i,j,k) for i,j,k in zip(a,b,radii)]))
    n=len(centers)
    params=[torch.cat([v[keep],extra]).contiguous() for v,extra in zip([x,q,s,o.flatten()],
        [centers,ft([1,0,0,0]).repeat(n,1),torch.full_like(centers,.005),torch.full((n,),.80,device='cuda')])]
    info.update(kept=int(keep.sum()),added=n,start=a.tolist(),end=b.tolist())
    (d/'layout.json').write_text(json.dumps(info,indent=2,default=float))
    print(c,'ESTIMATE',info['model'],info['n'],info.get('angle',info.get('loss')),flush=True)
    return params
@torch.inference_mode()
def run(c):
    d=D/c;d.mkdir(exist_ok=True,parents=True)
    p=field(c,'tgs')
    render(c,'raw',p)
    if c!='W98':render(c,'fit',improve(c,p))
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[1:] or CASES:run(c)
