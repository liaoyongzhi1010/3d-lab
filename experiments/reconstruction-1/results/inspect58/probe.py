"""Visual diagnostic only, no GT or object-part metadata."""
from shared import *
import torch,sys
from gsplat import rasterization
from pipeline import cameras,encode
from real37_geometry import ref_cam,seed_all
def ft(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda').contiguous()
def cached(i):
    with np.load(raw(i)) as q:return [ft(q[k]) for k in ('xyz','rotation','scale','opacity')]
@torch.no_grad()
def predict(net,i,flip=False):
    seed_all(42)
    im=Image.open(reference(i)[0]/'input.png').convert('RGBA')
    f=float(cameras(size=640)[1][0,0,0])
    h=round(f*np.tan(np.deg2rad(20)))
    img=im.crop((320-h,320-h,320+h,320+h)).resize((252,252),Image.Resampling.LANCZOS)
    if flip:img=img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    arr=ft(np.asarray(img,dtype='f')/255)
    a=arr[...,3:];rgb=arr[...,:3]*a+1-a
    v,k=ref_cam(252);K=k[0];K[0,0]=K[1,1]=252*f/(2*h)
    norm=K.clone();norm[:2]/=252
    batch=dict(rgb_cond=rgb[None,None],mask_cond=a[None,None],intrinsic_cond=K[None,None],intrinsic_normed_cond=norm[None,None],c2w_cond=torch.linalg.inv(v)[:,None].contiguous())
    g=net._forward(batch)['gs']
    x,q,s,o=[t.detach().float().contiguous() for t in (g.xyz,g.rotation,g.scaling,g.opacity.flatten())]
    if flip:
        x[:,1]*=-1;q[:,[1,3]]*=-1
    return x,q,s,o
@torch.no_grad()
def render(params,scale=1.,opacity=1.):
    x,q,s,o=params
    E,K=map(ft,cameras())
    A,Z,_=rasterization(x,q,s*scale,o*opacity,torch.zeros_like(x),E,K,320,320,render_mode='ED',near_plane=.05,far_plane=10.)
    return A[...,0].cpu().numpy(),Z[...,0].cpu().numpy()
def store(f,p):
    temp=f.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**{name:t.cpu().numpy() for name,t in zip(['xyz','rotation','scale','opacity'],p)})
    temp.replace(f)
def load(f):
    with np.load(f) as z:return [ft(z[k]) for k in ['xyz','rotation','scale','opacity']]
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    from depth35_tgs import model_tgs
    cases=all_ids()[:3];net=model_tgs()
    for i in cases:
        out=root/'probe'/i;out.mkdir(parents=True,exist_ok=True)
        a=cached(i)
        for name,flip in [('rgb',False),('mirror',True)]:
            if not (out/(name+'.npz')).exists():store(out/(name+'.npz'),predict(net,i,flip))
        sets=[a,load(out/'rgb.npz'),load(out/'mirror.npz')]
        found={}
        for k,p in enumerate(sets):
            for sc in [1.,.75,.55]:
                d,alpha=render(p,sc)
                found[str(k)+'_'+str(sc)]=np.packbits(alpha>.5)
        np.savez_compressed(out/'flags.npz',**found)
        print('OK',i,flush=True)
