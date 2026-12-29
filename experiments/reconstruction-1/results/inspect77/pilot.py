"""FreeSplatter-O 3DGS. Known rig is used only for similarity registration."""
import cv2,torch,sys,os
from prepare import *
from pipeline import cameras,seed_all,LAB,CKPT
from omegaconf import OmegaConf
from safetensors.torch import load_file

def rigs(poses):
    # Similarity from the model's first-camera coordinate frame to the known nominal rig.
    e=cameras()[0]
    target=np.linalg.inv(e)
    u,_,vt=np.linalg.svd((target[:,:3,:3]@poses[:,:3,:3].transpose(0,2,1)).sum(0))
    r=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    x=poses[:,:3,3]@r.T;y=target[:,:3,3]
    dx=x-x.mean(0);dy=y-y.mean(0)
    scale=float(np.clip((dx*dy).sum()/max((dx*dx).sum(),1.e-5),.45,2.2))
    t=y.mean(0)-scale*x.mean(0)
    err=np.rad2deg(np.arccos(np.clip((np.trace(target[:,:3,:3].transpose(0,2,1)@r@poses[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
    return r,t,scale,err

ANGLES=[(90,0),(270,0),(115,12),(190,15),(305,0),(40,0)]
def novel(r,t,scale):
    views=[]
    for a,h in np.deg2rad(ANGLES):
        v=-np.array([np.cos(h)*np.cos(a),np.cos(h)*np.sin(a),np.sin(h)])
        x=np.cross([0,0,-1],v);x/=np.linalg.norm(x)
        e=np.eye(4)
        e[:3,:3]=[x,np.cross(v,x),v]
        e[:3,3]=(e[:3,:3]@t+[0,0,2])/scale
        e[:3,:3]=e[:3,:3]@r
        views.append(np.linalg.inv(e))
    return torch.tensor(np.stack(views),device='cuda',dtype=torch.float32)
def grid(x):
    return np.asarray(np.rint(255*x.clip(0,1)),dtype='uint8')
@torch.inference_mode()

def render(model,c,arm,f,d):
    from freesplatter.utils.recon_util import estimate_focal
    out=d/(arm+'-field.json')
    src=json.loads((d/(arm+'-input.json')).read_text())
    m=d/(arm+'-masks.png')
    assert sha(f)==src['source'] and sha(m)==src['mask']
    if out.exists():
        assert json.loads(out.read_text())['source']==sha(f)
        return
    seed_all(42);cv2.setRNGSeed(42)
    raw=Image.open(f).convert('RGB')
    alphas=Image.open(m)
    images=[];masks=[]
    for i in range(6):
        x,y=(i%2)*320,(i//2)*320
        rgba=raw.crop((x,y,x+320,y+320))
        rgba.putalpha(alphas.crop((i*320,0,i*320+320,320)))
        tile=torch.from_numpy(np.array(rgba.resize((512,512),Image.Resampling.LANCZOS))).float()/255
        rgb,a=tile[:,:,:3],tile[:,:,3:]
        images.append((rgb*a+(1-a)).permute(2,0,1))
        masks.append((a>.5).permute(2,0,1).float())
    images,masks=torch.stack(images).cuda(),torch.stack(masks).cuda()
    with torch.autocast('cuda',dtype=torch.float16):g=model.forward_gaussians(images[None]).float()
    points=g[0,:512**2,:3].reshape(512,512,3)
    first=estimate_focal(points,pp=model.pp.to(images),mask=masks[0])
    cams,focals=model.estimate_poses(images,g,masks=masks,focals=first.reshape(1).repeat(6),pnp_iter=10)
    r,t,s,err=rigs(cams.detach().cpu().numpy())
    g=g[:,torch.sigmoid(g[0,:,3+model.sh_dim])>=1/255].contiguous()
    assert torch.isfinite(g).all() and torch.isfinite(cams).all()
    views=novel(r,t,s)
    focal=cameras(size=320)[1][0,0,0]/320
    k=torch.tensor([float(focal),float(focal),.5,.5],device='cuda').repeat(len(ANGLES),1)
    result=model.forward_renderer(g,views[None],k[None],render_size=(320,320))
    alpha=result['alpha'][0,:,0]
    rgb=result['image'][0].permute(0,2,3,1)-.5*(1-alpha[...,None])
    assert torch.isfinite(rgb).all() and torch.isfinite(alpha).all()
    for key,tensor in [('field',rgb),('alpha',alpha)]:
        Image.fromarray(np.hstack(grid(tensor.cpu().numpy()))).save(d/(arm+'-'+key+'.png'))
    gs=model.gs_renderer.gaussian_model
    assert gs.get_scaling.shape==(g.shape[1],3) and not model.use_2dgs
    ply=d/(arm+'.ply')
    gs.save_ply(str(ply))
    np.savez(d/(arm+'-poses.npz'),camera=cams.cpu().numpy(),render=views.cpu().numpy(),intrinsic=k.cpu().numpy(),error=err)
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(source=sha(f),mask='u2net',arm=arm,angles=ANGLES,splats=g.shape[1],scale=s,ply=sha(ply),
             poses_mean_error_deg=float(err.mean()),render=sha(d/(arm+'-field.png'))),indent=2))
    tmp.replace(out)
    print(c,arm,g.shape[1],round(float(err.mean()),3),flush=True)
if __name__=='__main__':
    from guard import unsafe
    import time
    cv2.setNumThreads(1)
    weights=load_file(CKPT/'FreeSplatter/freesplatter-object.safetensors',device='cpu')
    assert not torch.cuda.is_initialized()
    print('Ready for A6000',flush=True)
    while unsafe():time.sleep(1.)
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    from freesplatter.utils.infer_util import instantiate_from_config
    model=instantiate_from_config(OmegaConf.load(LAB/'repos/FreeSplatter/configs/freesplatter-object.yaml').model)
    model.load_state_dict(weights,assign=True)
    model.eval().cuda()
    pending=[r for r in jobs() if not (r[3]/(r[1]+'-field.json')).exists()]
    while pending:
        active=[r for r in pending if valid(r)]
        if not active:
            # Avoid holding GPU memory if segmentation is lagging.
            print('WAIT_MASKS',len(pending),flush=True)
            break
        for row in active:
            render(model,*row)
            pending.remove(row)
    print('PEAK_MIB',torch.cuda.max_memory_reserved()/1048576)
