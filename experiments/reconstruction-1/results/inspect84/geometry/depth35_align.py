"""Register an unposed TRELLIS asset to the known source camera, without looking at target views."""
from depth35_core import *
from scipy.spatial.transform import Rotation
N=128
def rotations(angles):
    return ft(Rotation.from_euler('zy',angles,degrees=True).as_matrix())
def metrics(g,rot,scale,offset,x,m):
    p,q,s,o,rgb=g
    v,k=ref_cam(N)
    v=v.repeat(len(rot),1,1);R=v[:,:3,:3].clone()
    v[:,:3,:3]=R@rot
    v[:,:3,3]=(v[:,:3,3]+(R@offset[:,:,None])[:,:,0])/scale[:,None]
    pred,a,_=rasterization(p,q,s,o,rgb,v,k.repeat(len(rot),1,1),N,N,render_mode='RGB',near_plane=.1,far_plane=8.)
    a=a[...,0]
    mask=1-(a*m).sum((1,2))/(a+m-a*m).sum((1,2)).clamp_min(.001)
    photo=(pred+1-a[...,None]-x).abs().mean(-1).sum((1,2))/m.sum()
    return mask+.7*photo
def pooled(rgb):
    return torch.nn.functional.interpolate(rgb.permute(2,0,1)[None],(N,N),mode='area')[0].permute(1,2,0)
def register(c,g):
    x,m=src(c);x=pooled(x);m=pooled(m[...,None].float())[...,0]
    p,q,s,o,rgb=g
    stride=max(1,len(p)//40000)
    sg=[t[::stride].contiguous() for t in g]
    sg[3]=1-(1.-sg[3])**stride
    best=[1.e6,None]
    def score(opts):
        for block in range(0,len(opts),12):
            t=ft(opts[block:block+12])
            v=metrics(sg,rotations(t[:,:2].cpu().numpy()),t[:,2],t[:,3:],x,m)
            j=int(v.argmin())
            if v[j]<best[0]:best[:]=[float(v[j]),opts[block+j]]
    score([[i,h,1.,0.,0.,0.] for i in range(0,360,15) for h in (-20,0,20)])
    for start,step in [(12,.06),(5,.025),(2,.01)]:
        a,b,k,_,u,v=best[1]
        score([[a+i,b+j,k,0.,u,v] for i in np.linspace(-start,start,5) for j in np.linspace(-start,start,5)])
        a,b,k,_,u,v=best[1]
        score([[a,b,k+l*step,0.,u+i*step,v+j*step] for l in range(-2,3) for i in range(-2,3) for j in range(-2,3)])
    return best
@torch.no_grad()
def run(c):
    srcfile=where(c)/'tre-native.pt'
    for _ in range(120):
        if srcfile.exists():break
        time.sleep(2)
    if not srcfile.exists():raise RuntimeError(str(srcfile))
    p,q,s,o,sh=torch.load(srcfile,weights_only=True,map_location='cuda')
    valid=o>=1/255
    g=[z[valid].contiguous() for z in (p,q,s,o,(sh*.2820947918+.5).clamp(0,1))]
    loss,opt=register(c,g)
    a,b,scale,_,u,v=opt
    R=Rotation.from_euler('zy',[a,b],degrees=True)
    p,q,s,o,col=g
    rr=R*Rotation.from_quat(q.cpu().numpy()[:,[1,2,3,0]])
    rotated=ft(rr.as_quat()[:,[3,0,1,2]].copy())
    aligned=(p@ft(R.as_matrix()).T*scale+ft([0,u,v]),rotated,s*scale,o)
    cache(c,'tre',aligned)
    print('POSE',c,loss,opt,flush=True)
    project(c,'tre',aligned,dict(transform=opt,source_loss=loss))
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[1:] or CASES:run(c)
