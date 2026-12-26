"""TGS official network with checkpointed DINOv2 and known input camera. Render with gsplat."""
from depth35_core import *
ROOT=LAB/'repos/TriplaneGaussian'
sys.path.insert(0,str(ROOT))
from infer import TGS
from tgs.utils.config import load_config
def model_tgs():
    cfg=load_config(str(ROOT/'config.yaml')).system
    for part in [cfg,cfg.pointcloud_generator]:
        part.image_tokenizer.pretrained_model_name_or_path=str(LAB/'checkpoints/dinov2-base')
    net=TGS(cfg)
    state=torch.load(LAB/'checkpoints/TGS/model_lvis_rel.ckpt',map_location='cpu',weights_only=True)['state_dict']
    msg=net.load_state_dict(state,strict=False)
    print('CHECK',len(state),len(msg.missing_keys),msg.missing_keys[:2],msg.unexpected_keys[:2],flush=True)
    assert all('image_tokenizer.model.' in k for k in msg.missing_keys),msg.missing_keys[:5]
    # Bypass the official preview only, keeping the native projection, triplane feature sampling and Gaussian decoder.
    def forward(codes,query_points,additional_features,**kw):
        feats=net.renderer.query_triplane(query_points,codes)
        g=net.renderer.forward_gs(torch.cat([feats,additional_features],dim=-1)[0],query_points[0])
        return dict(gs=g)
    net.renderer.forward=forward
    return net.eval().cuda()
@torch.no_grad()
def run(net,c):
    seed_all(42)
    im=Image.open(X/c/'input.png').convert('RGBA')
    # 40-degree conditioning lens in the TGS training configuration. Central crop preserves f in pixels.
    f=float(cameras(size=640)[1][0,0,0])
    half=round(f*math.tan(math.radians(20)))
    arr=ft(np.array(im.crop((320-half,320-half,320+half,320+half)).resize((252,252))).astype('f')/255)
    m=arr[...,3:];rgb=arr[:,:,:3]*m+1-m
    v,k=ref_cam(252)
    K=k[0];K[0,0]=K[1,1]=252*f/(half*2)
    norm=K.clone();norm[:2]/=252
    batch=dict(rgb_cond=rgb[None,None],mask_cond=m[None,None],intrinsic_cond=K[None,None],intrinsic_normed_cond=norm[None,None],
               c2w_cond=torch.linalg.inv(v)[:,None].contiguous())
    tic=time.monotonic()
    g=net._forward(batch)['gs']
    params=(g.xyz,g.rotation,g.scaling,g.opacity.reshape(-1))
    print('FIELD',c,len(g.xyz),g.xyz.min(0).values.tolist(),g.xyz.max(0).values.tolist(),flush=True)
    cache(c,'tgs',params)
    project(c,'tgs',params,dict(crop=2*half,seconds=time.monotonic()-tic))
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    model=model_tgs()
    for c in sys.argv[1:] or CASES:run(model,c)
