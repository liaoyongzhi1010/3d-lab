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
