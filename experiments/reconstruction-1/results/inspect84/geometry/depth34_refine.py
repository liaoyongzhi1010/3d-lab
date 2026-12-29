"""One-image reprojection of the SI field, source visibility and uncertainty from depth moments."""
import sys,math,json
from depth34_prepare import F,CASES,encode,cameras,Image,torch,np
from gsplat import rasterization
import cv2
def grid(a):
    return a.reshape(3,2,320,320).transpose(0,2,1,3).reshape(960,640)
def fp(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
def render(d,x,q,s,op,tag):
    e,k=map(fp,cameras())
    # First two moments are estimated with the same view-dependent splat weights.
    z=[];a=[];std=[]
    for E,K in zip(e,k):
        r=x@E[2,:3]+E[2,3]
        feat=torch.stack([r,r*r,torch.ones_like(r)],dim=1)
        rgb,alpha,_=rasterization(x,q,s,op,feat,E[None],K[None],320,320,render_mode='RGB')
        vals=rgb[0]/alpha[0].clamp_min(1.e-6)
        z.append(vals[...,0]);a.append(alpha[0,...,0])
        std.append((vals[...,1]-vals[...,0]**2).clamp_min(0).sqrt())
    z,alpha,sigma=[torch.stack(u).cpu().numpy() for u in (z,a,std)]
    m=alpha>.5
    # Clip isolated outliers before per-view encoding. No extrapolation outside the silhouette.
    for i in range(6):
        lo,hi=np.quantile(z[i][m[i]],[.005,.995])
        z[i]=np.clip(z[i],lo,hi)
    conf=alpha*np.exp(-sigma/.12)
    weight=[]
    for mask,cf in zip(m,conf):
        # A short halo carries silhouette boundaries across different UNet feature scales.
        strength=cv2.dilate(cf,np.ones((9,9),np.uint8))
        strength=cv2.GaussianBlur(strength,(0,0),4)
        weight.append(np.clip(strength,0,1))
    weight=np.stack(weight)
    encode(z,m).save(d/(tag+'.png'))
    Image.fromarray(np.rint(255*grid(weight)).astype('uint8')).save(d/(tag+'conf.png'))
    np.savez_compressed(d/(tag+'.npz'),mask=m,depth=z,confidence=weight,sigma=sigma)
    print('REFINE',d.name,tag,m.sum((1,2)).tolist(),float(weight[m].mean()),flush=True)
def transform(d):
    with np.load(d/'si/points.npz') as data:x,q,s,op=[fp(data[n]) for n in ('x','q','s','op')]
    im=Image.open(d/'input.png')
    assert im.size==(640,640)
    mask=np.array(im.getchannel('A'))>127
    a,b,c,h=im.getchannel('A').getbbox()
    ref=Image.open(d/'reference.png')
    n=ref.width;off=fp([a-(n-c+a)//2,b-(n-h+b)//2])
    f=n/(2*math.tan(math.radians(49.13434264)*.5))
    f0=cameras(size=640)[1][0,0,0]
    uv=x[:,1:]*fp([1,-1])*f/(2-x[:,:1])+n/2+off
    # Perspective-correct change of crop. Transverse scale follows from the original intrinsics.
    fac=float(f/f0)
    u=x[:,0]*fac
    yz=(uv-320)*fp([1,-1])*(2-u[:,None])/float(f0)
    pts=torch.cat([u[:,None],yz],1)
    dist=fp(cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5))
    idx=uv.long().clamp(0,639)
    delta=dist[idx[:,1],idx[:,0]]
    radius=(s.max(1).values*f/(2-x[:,0])).clamp(1.5,10.)
    op=op*torch.exp(-.5*(delta/radius)**2)
    # Keep uncertain silhouette samples soft instead of cutting a mask into the output.
    return pts,q,s*fac,op
@torch.inference_mode()
def run(c):
    d=F/c
    p=transform(d)
    render(d,*p,'R')
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in sys.argv[1:] or CASES:run(c)
