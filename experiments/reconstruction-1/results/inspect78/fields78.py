"""Predict 3D Gaussians from the six archived generated views, never from GT."""
import sys,os,time,hashlib,json
from pathlib import Path
from guard import unsafe
if __name__=="__main__" and "--check" not in sys.argv:
    while unsafe(os.getpid()):time.sleep(1.)
import numpy as np
from PIL import Image
import cv2
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from omegaconf import OmegaConf
from depth_anything_3.cfg import create_object
from depth_anything_3.utils.geometry import as_homogeneous
from e3nn.o3 import wigner_D
from pipeline import seed_all,cameras
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'inspect77'
RES=504
ANGLES=[(90,0),(270,0),(115,12),(190,15),(305,0),(40,0)]
WEIGHTS='1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001'
PRIORITY=['transfer/Q03-42','side/Q06-42','./X216-2026','./H14-42','./X214-123','transfer/Q04-42','./X210-123','side/Q01-42']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def tag(r):return f"{r['id']}-{r['seed']}"
def jobs():
    tasks=[]
    for part in ['.','transfer','side']:
        for r in read(PRIOR/part/'plan.json'):
            for arm in 'FA':
                key=part+'/'+tag(r)
                tasks.append((key,part,r,arm))
    assert len(tasks)==180
    return sorted(tasks,key=lambda t: PRIORITY.index(t[0]) if t[0] in PRIORITY else 100)
def locate(part,r,a):
    base=PRIOR/part
    f=(ROOT.parent if part=='.' else base)/r[a][0]
    d0=base/'fields'/tag(r)
    mask=d0/(a+'-masks.png')
    t=read(d0/(a+'-input.json'))
    assert sha(f)==r[a][1]==t['source'] and sha(mask)==t['mask']
    return f,mask,ROOT/part/'fields'/tag(r)
def compose(f,m):
    rgb=Image.open(f).convert('RGB')
    alpha=Image.open(m).convert('L')
    assert rgb.size==(640,960) and alpha.size==(1920,320)
    images=[]; masks=[]
    for i in range(6):
        x,y=i%2*320,i//2*320
        tile=rgb.crop((x,y,x+320,y+320))
        tile.putalpha(alpha.crop((i*320,0,i*320+320,320)))
        # Identical 512x512 white composite to inspect77, then model-native resize.
        z=np.asarray(tile.resize((512,512),Image.Resampling.LANCZOS)).astype(np.float32)/255.
        c=np.rint(255*(z[:,:,:3]*z[:,:,3:]+(1-z[:,:,3:]))).astype('uint8')
        images.append(cv2.resize(c,(RES,RES),interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize((z[:,:,3]>.5).astype('uint8'),(RES,RES),interpolation=cv2.INTER_NEAREST)>0)
    im=torch.tensor(np.stack(images),device='cuda').float()/255.
    im=(im-im.new_tensor([.485,.456,.406]))/im.new_tensor([.229,.224,.225])
    return im.permute(0,3,1,2).contiguous().unsqueeze(0),torch.tensor(np.stack(masks),device='cuda').flatten()
def register(cams):
    # As in inspect77, align rotations by orthogonal Procrustes, centres by least squares.
    target=np.linalg.inv(cameras()[0].astype(np.float64))
    u,_,vt=np.linalg.svd((target[:,:3,:3]@cams[:,:3,:3].transpose(0,2,1)).sum(0))
    r=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    x=cams[:,:3,3]@r.T;y=target[:,:3,3]
    dx=x-x.mean(0);dy=y-y.mean(0)
    # DA3's world is not in FreeSplatter units. Keep the physical scale positive.
    denom=max((dx*dx).sum(),1.e-12)
    raw=float((dx*dy).sum()/denom)
    s=raw if raw>1.e-6 else np.sqrt((dy*dy).sum()/denom)
    t=y.mean(0)-s*x.mean(0)
    err=np.rad2deg(np.arccos(np.clip((np.trace(target[:,:3,:3].transpose(0,2,1)@r@cams[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
    views=[]
    for az,el in np.deg2rad(ANGLES):
        v=-np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        right=np.cross([0,0,-1.],v);right/=np.linalg.norm(right)
        e=np.eye(4)
        e[:3,:3]=[right,np.cross(v,right),v]
        e[:3,3]=(e[:3,:3]@t+[0,0,2])/s
        e[:3,:3]=e[:3,:3]@r
        views.append(np.linalg.inv(e))
    return np.stack(views),s,raw,err
def saveply(path,means,scales,rot,opacity,sh):
    attrs=['x','y','z','nx','ny','nz']+[f'f_dc_{k}' for k in range(3)]+[f'f_rest_{k}' for k in range(24)]+['opacity']+[f'scale_{k}' for k in range(3)]+[f'rot_{k}' for k in range(4)]
    raw=torch.cat([means,torch.zeros_like(means),sh[:,:,0],sh[:,:,1:].flatten(1),torch.logit(opacity[:,None],eps=1e-6),scales.log(),rot],dim=1)
    assert raw.shape[1]==len(attrs) and torch.isfinite(raw).all()
    with path.open('wb') as fp:
        fp.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(raw)+''.join('property float '+k+'\n' for k in attrs)+'end_header\n').encode('ascii'))
        raw.cpu().numpy().astype('<f4',copy=False).tofile(fp)
def load_model():
    net=create_object(OmegaConf.load(ROOT/'weights/config.json').config)
    w={k.removeprefix('model.'):v for k,v in load_file(ROOT/'weights/model.safetensors').items()}
    state=net.state_dict()
    for k in set(state)-set(w):
        other=k.replace('output_conv2_aux.'+k.split('output_conv2_aux.')[1][0],'output_conv2_aux.0')
        assert other in w and state[k].data_ptr()==state[other].data_ptr(),k
        w[k]=w[other]
    net.load_state_dict(w,strict=True)
    del w,state
    net.eval()
    print("All checkpoint parameters verified. Waiting on guard.",flush=True)
    while unsafe(os.getpid()):time.sleep(1.)
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.34)
    return net.cuda()
@torch.inference_mode()
def make(net,key,part,r,a):
    from gsplat import rasterization
    f,mask,d=locate(part,r,a)
    d.mkdir(parents=True,exist_ok=True)
    out=d/(a+'-field.json')
    if out.exists():
        rec=read(out)
        assert sha(f)==rec['source'] and sha(mask)==rec['mask_sha'] and sha(__file__)==rec['script']
        return
    start=time.monotonic()
    seed_all(42);cv2.setRNGSeed(42)
    images,fg=compose(f,mask)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=net(images,infer_gs=True)
    gs=z.gaussians
    cams=np.linalg.inv(as_homogeneous(z.extrinsics)[0].float().cpu().numpy().astype(np.float64))
    assert cams.shape==(6,4,4)
    views,scale,raw,err=register(cams)
    means,scales,rot,opacity,sh=[t[0].float() for t in [gs.means,gs.scales,gs.rotations,gs.opacities,gs.harmonics]]
    opacity=opacity.flatten()
    assert sh.shape==(fg.numel(),3,9) and opacity.shape==fg.shape
    keep=fg & (opacity>=1/255) & (scales>0).all(1)
    means,scales,rot,opacity,sh=[v[keep].contiguous() for v in [means,scales,rot,opacity,sh]]
    assert all(torch.isfinite(t).all() for t in [means,scales,rot,opacity,sh]) and len(means)>0
    K=cameras(size=320)[1]
    intrinsic=K[:,[0,1,0,1],[0,1,2,2]]/320
    E=torch.tensor(np.linalg.inv(views),device='cuda',dtype=torch.float32)
    outimg,alphas,_=rasterization(means=means,scales=scales,quats=rot,opacities=opacity,colors=sh.transpose(1,2).contiguous(),
        viewmats=E,Ks=torch.tensor(K,device='cuda'),width=320,height=320,sh_degree=2,backgrounds=means.new_full((6,3),.5),packed=False)
    assert torch.isfinite(outimg).all() and torch.isfinite(alphas).all()
    for dest,tensor in [('field',outimg),('alpha',alphas[...,0])]:
        v=np.rint(255*np.clip(tensor.cpu().numpy(),0,1)).astype(np.uint8)
        Image.fromarray(np.hstack(v)).save(d/(a+'-'+dest+'.png'))
    ply=d/(a+'.ply')
    saveply(ply,means,scales,rot,opacity,sh)
    np.savez(d/(a+'-poses.npz'),camera=cams,render=views,intrinsic=intrinsic,error=err,
             input_k=z.intrinsics[0].float().cpu().numpy())
    rec=dict(id=r['id'],seed=r['seed'],arm=a,source=sha(f),mask='u2net',mask_sha=sha(mask),angles=ANGLES,
        model='DA3-GIANT-1.1',checkpoint=WEIGHTS,script=sha(__file__),resolution=RES,mode='unposed',
        splats=len(means),scale=scale,raw_scale=raw,poses_mean_error_deg=float(err.mean()),ply=sha(ply),
        render=sha(d/(a+'-field.png')),alpha=sha(d/(a+'-alpha.png')),peak_mib=torch.cuda.max_memory_reserved()/2**20,
        seconds=round(time.monotonic()-start,3))
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec,indent=2,allow_nan=False))
    tmp.replace(out)
    print('DONE',key,a,len(means),round(scale,4),round(float(err.mean()),2),rec['seconds'],rec['peak_mib'],flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    work=jobs()
    if '--pilot' in sys.argv:work=work[:6]
    if '--check' in sys.argv:
        for _,part,r,a in work:locate(part,r,a)
        print('VERIFIED',len(work))
    else:
        model=load_model()
        for args in work:make(model,*args)
        print('COMPLETE',len(work))
