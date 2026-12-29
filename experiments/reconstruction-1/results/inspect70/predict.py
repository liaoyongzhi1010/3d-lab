"""Single source image only. No ground truth masks, target RGB, labels or scores."""
from guard import unsafe
import time
while unsafe():time.sleep(2)
from common import *
import torch
from real37_geometry import ft,cameras,seed_all,ref_cam,rasterization,predict
from depth35_tgs import TGS,load_config,ROOT,LAB
from torch.nn.functional import interpolate
os.environ['HF_HUB_OFFLINE']='1'
def setup():
    cfg=load_config(str(ROOT/'config.yaml')).system
    for part in [cfg,cfg.pointcloud_generator]:
        part.image_tokenizer.pretrained_model_name_or_path=str(LAB/'checkpoints/dinov2-base')
    net=TGS(cfg)
    state=torch.load(LAB/'checkpoints/TGS/model_lvis_rel.ckpt',map_location='cpu',weights_only=True)['state_dict']
    msg=net.load_state_dict(state,strict=False)
    assert all('image_tokenizer.model.' in k for k in msg.missing_keys)
    def forward(codes,query_points,additional_features,**kw):
        f=net.renderer.query_triplane(query_points,codes)
        return dict(gs=net.renderer.forward_gs(torch.cat([f,additional_features],dim=-1)[0],query_points[0]))
    net.renderer.forward=forward
    return net.eval()
def colour(net,im):
    seed_all(42)
    f=float(cameras(size=640)[1][0,0,0]);half=round(f*math.tan(math.radians(20)))
    img=im.crop((320-half,320-half,320+half,320+half)).resize((252,252),Image.Resampling.LANCZOS)
    a=ft(np.asarray(img.getchannel('A'),dtype='f')/255)[...,None]
    rgb=ft(np.asarray(img.convert('RGB'),dtype='f')/255)*a+1-a
    v,k=ref_cam(252)
    K=k[0];K[0,0]=K[1,1]=252*f/(2*half)
    norm=K.clone();norm[:2]/=252
    batch=dict(rgb_cond=rgb[None,None],mask_cond=a[None,None],intrinsic_cond=K[None,None],intrinsic_normed_cond=norm[None,None],c2w_cond=torch.linalg.inv(v)[:,None].contiguous())
    g=net._forward(batch)['gs']
    return tuple(t.detach().float().contiguous() for t in (g.xyz,g.rotation,g.scaling,g.opacity.flatten()))
def project(p):
    x,q,s,o=p
    sv,sk=ref_cam(320)
    _,al,_=rasterization(x,q,s,o,torch.zeros_like(x),sv,sk,320,320,render_mode='ED',near_plane=.05,far_plane=10.)
    v,k=map(ft,cameras())
    out=[]
    for E,K in zip(v,k):
        z=x@E[2,:3]+E[2,3]
        f=torch.stack((z,z*z,torch.ones_like(z)),1)
        r,a,_=rasterization(x,q,s,o,f,E[None],K[None],320,320,near_plane=.05,far_plane=10.)
        out.append(torch.stack([r[0,:,:,0]/a[0,:,:,0].clamp_min(1e-6),a[0,:,:,0]]))
    z,a=torch.stack(out,1).cpu().numpy()
    return z,a,al[0,:,:,0].cpu().numpy()
@torch.no_grad()
def process(i,net):
    anchor=Path('../inspect65/bases')/i
    gs=next(d/'gs_raw.npz' for d in (Path('../chapter47/raw')/i,Path('../paired43')/i) if (d/'gs_raw.npz').exists())
    report=read(Path('../inspect57/gen')/i/'record.json')
    assert sha(gs)==report['gs'] and sha(anchor/'input.png')==report['input']
    saved=home/'data'/i
    saved.mkdir(parents=True,exist_ok=True)
    im=Image.open(anchor/'input.png').convert('RGBA')
    if (saved/'meta.json').exists():return
    with np.load(gs) as p:
        g=[ft(p[k]) for k in ('xyz','rotation','scale','opacity')]
    pred=colour(net,im)
    info=dict(id=i,raw=sha(gs),input=sha(anchor/'input.png'),base=sha(anchor/'raw.png'),script=sha(__file__),device=torch.cuda.get_device_name(),seed=42)
    for orig,cal,p in [('F','K',g),('C','B',pred)]:
        z,a,src=project(p)
        fit=threshold(im,src)
        info[orig+'_fit']=fit
        Image.fromarray((src*255).round().clip(0,255).astype('uint8')).save(saved/(orig+'-source.png'))
        for arm,t in [(orig,.5),(cal,fit['t'])]:
            dep=encode(z,a,t)
            if arm=='F':
                prior=np.asarray(Image.open(anchor/'raw.png').convert('RGBA'))
                info['replay_max']=int(np.abs(dep.astype('i')-prior).max())
                info['replay_pixels']=int((dep[...,0]!=prior[...,0]).sum())
                assert np.array_equal(prior[...,3],dep[...,3]) and info['replay_max']<=1
            Image.fromarray(dep).save(saved/(arm+'.png'))
            info[arm]=sha(saved/(arm+'.png'))
        np.savez_compressed(saved/(orig+'-rays.npz'),alpha=a,depth=z,src=src)
    np.savez_compressed(saved/'rgb-field.npz',**{k:p.cpu().numpy() for k,p in zip(('xyz','rotation','scale','opacity'),pred)})
    write(saved/'meta.json',info)
    print('TGS',i,info['replay_pixels'],info['F_fit']['t'],info['C_fit']['t'],flush=True)
if __name__=='__main__':
    order=['N04','H05','X214','X162','X217','X082']
    todo=[i for i in dict.fromkeys(order+[x['id'] for x in plan]) if not (home/'data'/i/'meta.json').exists()]
    if todo:
        net=setup()

        print('TGS model ready',len(todo),flush=True)
        while True:
            while unsafe(os.getpid()):time.sleep(.8)
            time.sleep(.75)
            if not unsafe(os.getpid()):break
        assert 'A6000' in torch.cuda.get_device_name()
        torch.cuda.set_per_process_memory_fraction(.22)
        net.cuda()
        for i in todo:process(i,net)
    print('TGS-DONE',flush=True)
