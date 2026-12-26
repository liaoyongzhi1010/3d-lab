"""Category-independent source-only Gaussian correction, no labels, target RGBs or layout fitting."""
from depth35_core import LAB,ft,ref_cam,cameras,encode,seed_all,raster,rasterization
from depth35_tgs import model_tgs
from PIL import Image
import math,time,sys,json,hashlib,torch,numpy as np,cv2
import torch.nn.functional as fn
D=LAB/'results/pilot-v1/report/real37'
def grid(a):
    return a.reshape(3,2,320,320).transpose(0,2,1,3).reshape(960,640)
@torch.no_grad()
def predict(net,im):
    seed_all(42)
    f=float(cameras(size=640)[1][0,0,0])
    half=round(f*math.tan(math.radians(20)))
    img=im.crop((320-half,320-half,320+half,320+half)).resize((252,252),Image.Resampling.LANCZOS)
    a=ft(np.asarray(img.getchannel('A'),dtype='f')/255)[...,None]
    # Feed three identical luminance planes. No RGB appearance informs geometry.
    gray=ft(np.asarray(img.convert('L'),dtype='f')/255)[...,None].repeat(1,1,3)
    rgb=gray*a+1-a
    v,k=ref_cam(252)
    K=k[0];K[0,0]=K[1,1]=252*f/(2*half)
    norm=K.clone();norm[:2]/=252
    batch=dict(rgb_cond=rgb[None,None],mask_cond=a[None,None],intrinsic_cond=K[None,None],intrinsic_normed_cond=norm[None,None],c2w_cond=torch.linalg.inv(v)[:,None].contiguous())
    g=net._forward(batch)['gs']
    return tuple(t.detach().float().contiguous() for t in (g.xyz,g.rotation,g.scaling,g.opacity.flatten()))
def calibrate(p,mask):
    # Fit one smooth flow in source-image coordinates, anchored in 3D.
    x,q,s,o=p;v,k=ref_cam(256)
    target=fn.interpolate(mask[None,None],(256,256),mode='area')[0,0]
    uvz=(x@v[0,:3,:3].T+v[0,:3,3])@k[0].T
    uv=(uvz[:,:2]/uvz[:,2:]/128.-1.).view(1,1,-1,2).detach()
    flow=torch.zeros((1,2,28,28),device='cuda',requires_grad=True)
    logits=torch.logit(o.clamp(1e-5,1-1e-5)).detach()
    adjust=torch.zeros_like(o,requires_grad=True)
    opt=torch.optim.Adam([dict(params=[flow],lr=.12),dict(params=[adjust],lr=.16)])
    def fit():
        delta=fn.grid_sample(flow,uv,align_corners=False,padding_mode='border')[0,:,0].T
        delta=delta.tanh()*.078*uvz[:,2:]/2.
        xyz=x+torch.stack([torch.zeros_like(delta[:,0]),delta[:,0],-delta[:,1]],1)
        op=(logits+adjust.clamp(-5,3)).sigmoid()
        return xyz.contiguous(),q,s,op
    def project(g):
        _,a=raster(g,v,k,256)
        a=a[0]
        loss=1-(a*target).sum()/(a+target-a*target).sum().clamp_min(1.)
        return loss,a
    start,a=project(p)
    best=float(start);result=p
    for j in range(60):
        opt.zero_grad(set_to_none=True)
        model=fit()
        mask_loss,alpha=project(model)
        if float(mask_loss.detach())<best:
            best=float(mask_loss.detach())
            result=tuple(y.detach().clone() for y in model)
        grad=(flow.diff(dim=2).square().mean()+flow.diff(dim=3).square().mean())
        penalty=.022*grad+.014*flow.square().mean()+.0018*(adjust**2).mean()
        loss=mask_loss+penalty
        loss.backward()
        opt.step()
    if float(start)-best<.005:return p,dict(source_before=1-float(start),source_best=1-best,accepted=False)
    return result,dict(source_before=1-float(start),source_best=1-best,accepted=True)

@torch.inference_mode()
def project(d,tag,p,mask):
    x,q,s,o=p
    v,k=ref_cam(640)
    dep,a=raster(p,v,k,640)
    uvz=(x@v[0,:3,:3].T+v[0,:3,3])@k[0].T
    uv=(uvz[:,:2]/uvz[:,2:]).floor().long()
    u,y=uv.clamp(0,639).T
    inside=(uv==uv.clamp(0,639)).all(-1)&(mask[y,u]>.5)
    delta=uvz[:,2]-dep[0,y,u]
    support=torch.where(inside,.42+.58*torch.exp(-.5*(delta/.06)**2)*a[0,y,u],.10)
    Image.fromarray((a[0].clamp(0,1)*255).byte().cpu().numpy()).save(d/(tag+'-source.png'))
    e,k=map(ft,cameras());out=[]
    for E,K in zip(e,k):
        z=x@E[2,:3]+E[2,3]
        feat=torch.stack([z,z*z,support],1)
        r,alpha,_=rasterization(x,q,s,o,feat,E[None],K[None],320,320,near_plane=.05,far_plane=10.)
        mean=r[0]/alpha[0].clamp_min(1.e-6)
        sigma=(mean[...,1]-mean[...,0].square()).clamp_min(0).sqrt()
        out.append(torch.stack([mean[...,0],alpha[0,...,0],sigma,mean[...,2]]))
    z,a,sigma,src=torch.stack(out,1).cpu().numpy()
    m=a>.5
    cf=a*src*np.exp(-sigma/.105)
    weights=[]
    for ma,b,f in zip(m,a,cf):
        halo=cv2.GaussianBlur(cv2.dilate(f,np.ones((7,7),np.uint8)),(0,0),2.2)
        weights.append(np.maximum.reduce([f,halo,.59*np.clip(1-2*b,0,1)]))
    w=np.stack(weights).clip(0,1)
    z=np.where(m,z,0)
    assert z.shape==(6,320,320) and np.isfinite(z).all()
    pack=encode(z,m)
    assert len(set(tile.tobytes() for tile in m))==6
    pack.save(d/(tag+'.png'))
    for label,arr in [('weight',w),('conf',cf)]:
        Image.fromarray(np.rint(grid(arr)*255).clip(0,255).astype('uint8')).save(d/(tag+'-'+label+'.png'))
    np.savez_compressed(d/(tag+'.npz'),depth=z,mask=m,alpha=a,confidence=cf,weight=w)
    return dict(area=m.sum((1,2)).tolist(),confidence=float(cf[m].mean()))
def main():
    assert 'A6000' in torch.cuda.get_device_name()
    model=model_tgs()
    for c in sys.argv[1:]:
        d=D/c;source=d/'input.png';sha=hashlib.sha256(source.read_bytes()).hexdigest()
        if (d/'calibration.json').exists():
            assert json.loads((d/'calibration.json').read_text())['input']==sha
            continue
        tick=time.monotonic()
        img=Image.open(source).convert('RGBA')
        mask=ft(np.asarray(img.getchannel('A'),dtype='f')/255)
        base=predict(model,img)
        calibrated,stats=calibrate(base,mask)
        for tag,params in [('raw',base),('opt',calibrated)]:
            stats[tag]=project(d,tag,params,mask)
        stats.update(input=sha,seconds=time.monotonic()-tick)
        (d/'calibration.json').write_text(json.dumps(stats,indent=2))
        print('FIELD',c,round(stats['source_before'],3),round(stats['source_best'],3),stats['accepted'],round(stats['seconds'],1),flush=True)
if __name__=='__main__':main()
