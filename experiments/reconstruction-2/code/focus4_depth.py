"""Obtain a second depth estimate from the generated keyframe; no other real RGB."""
from stretch3_prepare import *
import initialize as z
@torch.no_grad()
def main():
    tic=f.start('depth',14000)
    with z.hydra.initialize_config_dir(config_dir=str(root/'code/flash3d/configs'),version_base=None):
        c=z.hydra.compose(config_name="config",overrides=["+experiment=layered_re10k","model.depth.version=v1","data_loader.batch_size=1","dataset.width=512","dataset.height=320","model.gaussian_rendering=false"])
    with z.patch('torch.hub.load',z.load_depth):net=z.GaussianPredictor(c)
    weights=torch.load(root/'models/model_re10k_v2.pth',map_location='cpu',weights_only=True)['model']
    state=net.load_state_dict({n:v for n,v in weights.items() if 'backproject_depth' not in n},strict=False)
    assert not [n for n in state.missing_keys if 'backproject_depth' not in n and '.unidepth.' not in n] and not state.unexpected_keys
    net.requires_grad_(False).eval().cuda()
    net.set_eval()
    for r in cases():
        d,src,old,K,T,_=setup(r)
        k=K[24].copy()
        k[:2,2]+=32
        im=f.image(d/'Video.png')
        inp={('color_aug',0,0):torch.nn.functional.pad(im[None],(32,)*4),('K_src',0):torch.tensor(k,dtype=torch.float32,device='cuda')[None]}
        o=net(inp)
        dep=o['depth',0][0,0,32:-32,32:-32].cpu().numpy()
        valid=np.load(d/'24.npz')['reg']==0
        front=np.load(d/'depth.npy')
        scale=float(np.median(front[valid]/dep[valid]))
        assert np.isfinite(dep).all() and dep.min()>0 and scale>0
        np.save(d/'generated_z.npy',dep*scale)
        f.report(tic,d/'generated_z.json',n=r['n'],scale=scale,median_error=float(np.median(abs(np.log(dep[valid]*scale/front[valid])))),sha=digest(Path(__file__)))
if __name__=='__main__':main()

