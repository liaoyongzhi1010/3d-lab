"""Measure which rays actually see new Gaussians. No target photographs in this module."""
from detail20_run import rows,base,paths
import json,sys,hashlib,time
import torch,cv2,numpy as np
from pathlib import Path
import scene as sc
from key20_sweep import inputs,f,load
from key20_fit import gpu
from structure_front import old_depth
from key20_size import sigma
from key20_ray import insert
from gate import temporal
from width_fit import wide
from PIL import Image
cv2.setNumThreads(2)
def smooth(x,s):return cv2.GaussianBlur(x,(0,0),s)
def img(pc,K,T):return f.render(pc,K,T).permute(1,2,0).cpu().numpy().clip(0,1)
def alpha(pc,K,T,old):
    fov=(sc.focal2fov(K[0,0],512),sc.focal2fov(K[1,1],320))
    P=sc.getProjectionMatrix(.01,100.,*fov,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
    V=gpu(T).T
    C=-V[3,:3]@V[:3,:3].T
    colors=torch.zeros_like(pc['xyz'])
    colors[old:,0]=1
    colors[:old,1]=1
    return sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,fov,(320,512),V.new_zeros((3,)),1,override_color=colors)['render'][0].cpu().numpy()
def devrows():
    src=base.parent/'key20'
    return [q for q in json.loads((src/'structure.json').read_text()) if q['eligible']]+[q for q in json.loads((src/'dev20.json').read_text()) if q['frame']>0]
def files(r,dev):
    k=r['scene']
    return ((base.parent/'key20'/k,base.parent/'widthpad'/k,base/'pilot'/k) if dev else (base/k,base/'init'/k,base/k))
def source_depth(loc):
    return np.load(loc/'wide_depth.npy')
def place(m,K,T,K0,Z,depth,flat):
    y,x=np.where(m)
    rays=gpu(np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T)
    C=gpu(-T[:3,:3].T@T[:3,3])
    direction=rays@gpu(T[:3,:3])
    z=gpu(depth[m]).clamp_min(.12)
    med=z.median().clamp_min(.25)
    if flat:ds=(.72*med).expand_as(z)[None]
    else:
        end=torch.where(z>.121,z,med).clamp(.35*med,1.75*med)
        ds=end[None]*torch.linspace(.97,.38,18,device='cuda')[:,None]
    pts=C+ds[...,None]*direction[None]
    q=pts@gpu(K0).T
    u,v=(q[...,:2]/q[...,2:].clamp_min(.01)).unbind(-1)
    off=(u< -30)|(u>542)|(v< -2)|(v>322)
    occ=pts[...,2]>1.05*gpu(Z)[v.long().clamp(0,319),(u+28).long().clamp(0,567)]
    valid=(q[...,2]>.10)&(off|occ)&(ds>.10)
    ok=valid.any(0)
    d=(ds*valid).amax(0)[ok]
    return C+direction[ok]*d[:,None],d,gpu(x).long()[ok],gpu(y).long()[ok]

def dens(X,K,T,K0,Z,d,mask,flat):
    c=place(mask,K,T,K0,Z,d,flat)
    return c

@torch.no_grad()
def run(r,dev,tag):
    folder,loc,b=files(r,dev)
    b.mkdir(exist_ok=True,parents=True)
    k=r['scene']
    src,tra,meta=inputs(folder,k)
    tick=f.start('detail',5800)
    K,T,K0=tra['K'][24],tra['T'][24],tra['K'][0]
    z0=source_depth(loc)
    W=load(loc)
    pc=torch.load(folder/'Uniform.pt',map_location='cuda',weights_only=True)
    count=len(pc['xyz'])
    m=np.load(src/'24.npz')
    missed=m['unseen']
    seen=m['visible']
    video=f.rgb(src/'video/24.png')
    prev=f.rgb(src/'video/23.png')
    A=img(W,K,T)
    R=img(pc,K,T)
    bias=np.median((video-A)[seen],axis=0).clip(-.15,.15)
    U=(video-bias).clip(0,1)
    z=old_depth(pc,K,T)
    size,alpha0=sigma(W,K,T)
    thresh=np.quantile(size[seen],.90)
    need=np.maximum(1-alpha0,np.clip((size-thresh)/max(thresh,.05),0,1))
    stable=smooth(temporal(video[:,:,::-1],prev[:,:,::-1]).astype('f'),2)
    compat=1/(1+(smooth(np.abs(U-A).mean(2),5)/.15)**2)
    # In addition to disocclusions, consider stretched splats near gaps.
    support=missed|((need>.55)&(cv2.dilate(missed.astype('uint8'),np.ones((41,41),'uint8'))>0))
    coords={'plane':place(missed,K,T,K0,z0,z,True),'ray':place(support,K,T,K0,z0,z,False)}
    for a in coords.values():assert len(a[0])>0
    S=smooth(R,2)
    residual=U-smooth(U,2)
    w=(stable*need*compat)[...,None]
    safe=S+.75*w*residual
    # A clip around the equal-fit colour bounds spurious changes to the broad tone.
    vlow=smooth(U,9)
    high=U-vlow
    delta=(vlow-smooth(R,9)).clip(-.08,.08)
    blend=S+stable[...,None]*(delta+.85*high)
    models={'Plane':('plane',safe),'Ray':('ray',safe),'Direct':('ray',U),'Bound':('ray',blend),
            'Soft':('ray',S+.32*stable[...,None]*(delta+high)),
            'Band':('ray',S+.6*stable[...,None]*residual),
            'Low':('ray',S),'Coherent':('ray',S+.70*(stable*compat)[...,None]*(delta+high))}
    def save(name,model):
        f.save(f.render(model,np.array(r['K']),np.array(r['T'])),b/(name+'.png'))
        f.save(f.render(model,tra['K'][0],tra['T'][0]),b/(name+'_0.png'))
        if dev:return
        torch.save({g:v.cpu() for g,v in model.items()},b/(name+'.pt'))
    if dev:
        for name in ['W','Uniform']:
            (b/(name+'.png')).write_bytes((folder/(name+'.png')).read_bytes())
        for name in ['mask.npz','GT.png']:
            # Do not open the reference. A scoring-only symlink is set up in the scoring program.
            if name=='mask.npz':(b/name).write_bytes((folder/name).read_bytes())
    else:
        f.save(f.render(W,tra['K'][0],tra['T'][0]),b/'W_0.png')
    np.savez_compressed(b/'guide.npz',need=need,stable=stable,compat=compat,missed=missed,seen=seen,support=support,depth=z)
    masks={}
    for name,(kind,col) in models.items():
        model=insert(pc,coords[kind],col.clip(0,1),K)
        save(name,model)
        if kind in masks:continue
        a=alpha(model,K,T,count)
        masks[kind]=dict(added=len(coords[kind][0]),mean_contribution=float(a[missed].mean()),visible_change=float(a[seen].mean()),coverage=float((a[missed]>.5).mean()))
        np.save(b/(kind+'_alpha.npy'),a)
        Image.fromarray((255*a.clip(0,1)).astype('uint8')).save(b/(kind+'_alpha.png'))
    f.report(tick,b/(tag+'.json'),scene=k,counts=masks,missed=int(missed.sum()),groups=list(models),source=meta['sha256_inputs'],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if __name__=='__main__':
    dev=sys.argv[1]=='pilot'
    for r in devrows() if dev else rows():
        if not dev and not (base/r['scene']/'Uniform.json').exists():continue
        if not (files(r,dev)[-1]/'first.json').exists():run(r,dev,'first')

