"""Follow-up on circular seats only. Symmetric reprojection to source mask, no target supervision."""
from tgs36_geometry import *
from depth34_prior import blue
from scipy.spatial.transform import Rotation
@torch.inference_mode()
def correct(c):
    d=D/c
    info=json.loads((d/'layout.json').read_text())
    x,q,s,o=field(c,'tgs')
    src=np.asarray(Image.open(X/c/'input.png'))
    mask=(src[:,:,3]>127)&~blue(src)
    target=ft(cv2.resize(mask.astype('f'),(192,192),interpolation=cv2.INTER_AREA))
    cut=np.mean(info['start'],axis=0)[2]-.043
    keep=(x[:,2]>cut)&(o.flatten()>.01)
    x,q,s,o=[v[keep].contiguous() for v in [x,q,s,o.flatten()]]
    def duplicate():
        # Rotate the same Gaussian samples at the seat about the vertical axis.
        # Preserve transmittance of coincident copies. No new color labels or target views.
        r=Rotation.from_quat(q.cpu().numpy()[:,[1,2,3,0]])
        ps=[];qs=[]
        for a in [0,90,180,270]:
            R=Rotation.from_euler('z',a,degrees=True)
            ps.append(x@ft(R.as_matrix()).T)
            qs.append(ft((R*r).as_quat()[:,[3,0,1,2]].copy()))
        return torch.cat(ps),torch.cat(qs),s.repeat(4,1),1-(1-o.repeat(4)).clamp_min(0)**.25
    v,k=ref_cam(192)
    def loss(p):
        _,a=raster(p,v,k,192)
        i=(a[0]*target).sum()
        return float(1-i/(target.sum()+a.sum()-i))
    before=loss([x,q,s,o])
    sym=duplicate()
    def resize(t):
        u,h,b=t
        y,r,w,op=sym
        return (y*ft([u,u,h])+ft([0,0,b]),r,w*(u*u*h)**(1./3),op)
    best=[loss(sym),(1.,1.,0.)]
    for delta in [.08,.04,.02,.01]:
        for j in [0,2,1,2]:
            old=best[1]
            for sign in [-2,-1,1,2]:
                t=list(old);t[j]+=sign*delta*[1.,1.55,.22][j]
                if not (.82<=t[0]<=1.22 and .68<=t[1]<=1.32 and abs(t[2])<.09):continue
                p=resize(t)
                val=loss(p)+.008*sum(abs(a-b) for a,b in zip(t,[1,1,0]))
                if val<best[0]:best=[val,t]
    chosen=resize(best[1]);after=loss(chosen)
    if after>=before:chosen=(x,q,s,o)
    # Preserve the exact same fitted leg Gaussians as D/E/F.
    centers=ft(np.concatenate([points(np.array(i),np.array(j),info['radius']) for i,j in zip(info['start'],info['end'])]))
    n=len(centers)
    params=[torch.cat([a,b]).contiguous() for a,b in zip(chosen,
        [centers,ft([1,0,0,0]).repeat(n,1),torch.full_like(centers,.005),torch.full((n,),.80,device='cuda')])]
    render(c,'seat',params)
    rec=dict(source_start=1-before,source_end=1-after,accept=after<before,transform=best[1])
    (d/'seat.json').write_text(json.dumps(rec,indent=2))
    print(c,rec,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in ['T10','T11','T12']:correct(c)
