"""Recover original frame-zero side strips. No other real RGB is decoded."""
import os,io,sys,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import single_fit as f
from freq_fit import idx
from prepare import root
padded=os.environ.get('WIDTH_PROTOCOL')=='padded'
out=root/'results'/('widthpad' if padded else 'sourcewidth')
out.mkdir(exist_ok=True,parents=True)
def track(test):
    if test:
        import final_tracks as ft
        return ft.test
    return f.dev_tracks
def prepare(test):
    tracks=track(test)
    for sh in sorted({tracks[n][1] for n in idx(test)}):
        entries=torch.load(root/f'data/test{sh}.torch',weights_only=True,map_location='cpu')
        for n in idx(test):
            k,h,j,_=tracks[n]
            if h!=sh:continue
            _,b,d,a,gen,held=f.paths(n,test)
            e=next(e for e in entries if e['key']==k)
            assert int(e['timestamps'][0])==a['timestamps'][0]
            im=Image.open(io.BytesIO(e['images'][0].numpy().tobytes())).convert('RGB')
            assert im.size==(640,360)
            center=im.crop((32,0,608,360)).resize((512,320),Image.Resampling.LANCZOS)
            assert center.tobytes()==Image.open(b/'source.png').convert('RGB').tobytes()
            # Map destination pixel centres through original crop transform (padding 28).
            wide=im.resize((568,320),Image.Resampling.LANCZOS,box=(.5,0,639.5,360))
            wide.paste(center,(28,0))
            loc=out/k
            loc.mkdir(exist_ok=True)
            wide.save(loc/'wide.png')
            print('source',k,flush=True)
        del entries

@torch.no_grad()
def init(test):
    import initialize as z
    from omegaconf import OmegaConf
    from unittest.mock import patch
    import hydra
    t=f.start('initialize',13000)
    with hydra.initialize_config_dir(config_dir=str(root/'code/flash3d/configs'),version_base=None):
        c=hydra.compose(config_name='config',overrides=['+experiment=layered_re10k','model.depth.version=v1','data_loader.batch_size=1','dataset.width=576' if padded else 'dataset.width=512','dataset.height=320','model.gaussian_rendering=false'])
    with patch('torch.hub.load',z.load_depth):net=z.GaussianPredictor(c)
    weights=torch.load(root/'models/model_re10k_v2.pth',map_location='cpu',weights_only=True)['model']
    state=net.load_state_dict({n:v for n,v in weights.items() if 'backproject_depth' not in n},strict=False)
    assert not [n for n in state.missing_keys if 'backproject_depth' not in n and '.unidepth.' not in n]
    assert not state.unexpected_keys
    net.requires_grad_(False).eval().cuda()
    net.set_eval()
    print('model seconds',time.monotonic()-t,flush=True)
    for n in idx(test):
        k,b,d,a,gen,held=f.paths(n,test)
        loc=out/k
        if (loc/'ready.json').exists():continue
        tick=f.start('one',9500)
        K,T=a['K'],a['T']
        K0=K[0].copy()
        K0[:2,2]+=32
        if padded:K0[0,2]+=32
        im=f.image(loc/'wide.png')
        assert torch.equal(im[:,:,28:-28],f.image(b/'source.png'))
        buffer=torch.nn.functional.pad(im[None],(4,4,0,0),mode='replicate') if padded else im[None]
        pad=32 if padded else 4
        inputs={('color_aug',0,0):torch.nn.functional.pad(buffer,(pad,pad,32,32)),('K_src',0):torch.tensor(K0,dtype=torch.float32,device='cuda')[None]}
        o=net(inputs)
        crop=36 if padded else 4
        depth=o['depth',0][0,0,32:-32,crop:-crop].cpu().numpy()
        z0=np.load(b/'depth_layers.npy')[0]
        # Keep the original world scale. Fit one scalar over shared visible image.
        scale=float(np.median(z0/depth[:,28:-28]))
        np.save(loc/'wide_depth.npy',depth*scale)
        pc={'xyz':o['gauss_means'][:,:3].transpose(1,2).reshape(-1,3).contiguous()*scale}
        for name in ['rotation','scaling','opacity','features_dc','features_rest']:
            v=o['gauss_'+name].permute(0,2,3,1)
            pc[name]=v.reshape(-1,v.shape[-1]//3,3).contiguous() if name.startswith('features') else v.reshape(-1,v.shape[-1]).contiguous()
        pc['scaling']*=scale
        assert len(pc['xyz'])==(491520 if padded else 442368) and all(torch.isfinite(v).all() for v in pc.values())
        torch.save({g:v.cpu() for g,v in pc.items()},loc/'wide.pt')
        (loc/'W').mkdir(exist_ok=True)
        for i in gen+held:f.save(f.render(pc,K[i],T[i]),loc/'W'/f'{i:02}.png')
        f.report(tick,loc/'ready.json',scene=k,seed=123,factor=scale,source_sha=hashlib.sha256((loc/'wide.png').read_bytes()).hexdigest())
if __name__=='__main__':
    op,split=sys.argv[1:]
    (prepare if op=='prepare' else init)(split=='test')
