"""Inspect the downstream Gaussian field itself. No mesh extraction or fitting to GT."""
import cv2,rembg
from den39_failures import *
from pipeline import mesh_assets,seed_all,cameras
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

ANGLES=[(90,0),(270,0),(105,12)]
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
def render(model,session,c,arm,ablate=False):
    from freesplatter.utils.recon_util import estimate_focal
    d=F/c
    f=d/(arm+'.png')
    if arm=='GT':
        src=ROOT/'report/visible31'/(c+'-42')
        assert sha(src/'GT.png')==read(src/'data.json')['hashes']['GT.png']
        if not f.exists():shutil.copyfile(src/'GT.png',f)
        assert sha(f)==sha(src/'GT.png')
    else:assert sha(f)==read(f.with_suffix('.json'))['rgb']
    suffix=arm+('-border' if ablate else '')
    out=d/(suffix+'-field.json')
    if out.exists():
        assert sha(f)==read(out)['source']
        return
    seed_all(42);cv2.setRNGSeed(42)
    raw=Image.open(f).convert('RGB')
    images=[];masks=[];alphas=[]
    for i in range(6):
        x,y=(i%2)*320,(i//2)*320
        rgb=raw.crop((x,y,x+320,y+320))
        if ablate:
            from real37_eval import mask
            rgba=rgb.convert('RGBA')
            rgba.putalpha(Image.fromarray(mask(np.asarray(rgb)).astype('uint8')*255))
        else:rgba=rembg.remove(rgb,session=session)
        alphas.append(np.array(rgba.getchannel('A')))
        tile=torch.from_numpy(np.array(rgba.resize((512,512),Image.Resampling.LANCZOS))).float()/255
        rgb,a=tile[:,:,:3],tile[:,:,3:]
        images.append((rgb*a+(1-a)).permute(2,0,1))
        masks.append((a>.5).permute(2,0,1).float())
    Image.fromarray(np.hstack(alphas)).save(d/(suffix+'-masks.png'))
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
        Image.fromarray(np.hstack(grid(tensor.cpu().numpy()))).save(d/(suffix+'-'+key+'.png'))
    torch.save(dict(gaussians=g.cpu(),poses=cams.cpu(),render=views.cpu(),K=k.cpu()),d/(suffix+'-field.pt'))
    out.write_text(json.dumps(dict(source=sha(f),mask='border' if ablate else 'u2net',arm=arm,angles=ANGLES,splats=g.shape[1],scale=s,
                 poses_mean_error_deg=float(err.mean()),render=sha(d/(suffix+'-field.png'))),indent=2))
    print(c,arm,g.shape[1],round(float(err.mean()),3),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    model,session=mesh_assets()
    for c in OBJECTS:
        for arm in ['A42','B42','G42','GT']:render(model,session,c,arm,'--border' in sys.argv)
