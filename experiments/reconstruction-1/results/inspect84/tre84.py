"""Original TRELLIS image-large diffusion model, Gaussian decoder only, seed 42.
Isolate unused mesh and radiance-field imports from the official tree. No sampler changes."""
from depth35_core import *
import os,shutil
from torchvision import transforms
os.environ.update(ATTN_BACKEND='xformers',SPCONV_ALGO='native',XFORMERS_DISABLED='1')
root=LAB/'checkpoints/TRELLIS-image-large'
def build():
    temp=Path(__file__).resolve().parent/'gaussian_only'
    src_repo=LAB/'repos/TRELLIS/trellis'
    pkg=temp/'trellis'
    if not pkg.exists():shutil.copytree(src_repo,pkg,ignore=shutil.ignore_patterns('__pycache__'))
    for name,allowed in [('__init__.py',''),('representations/__init__.py','from .gaussian import Gaussian\n'),('models/structured_latent_vae/__init__.py','from .decoder_gs import SLatGaussianDecoder, ElasticSLatGaussianDecoder\n')]:
        (pkg/name).write_text(allowed)
    sys.path.insert(0,str(temp))
    from trellis.pipelines import TrellisImageTo3DPipeline
    path=temp/'model';path.mkdir(exist_ok=True)
    info=json.loads((root/'pipeline.json').read_text())
    m=info['args']['models']
    info['args']['models']={k:str(root/v) for k,v in m.items() if k in ('sparse_structure_decoder','sparse_structure_flow_model','slat_decoder_gs','slat_flow_model')}
    # Use absolute paths via a local configuration link, never trigger remote model downloads.
    info['args']['models']={k:m[k] for k in info['args']['models']}
    if not (path/'ckpts').exists():(path/'ckpts').symlink_to(root/'ckpts',target_is_directory=True)
    (path/'pipeline.json').write_text(json.dumps(info))
    def init(self,name):
        assert name=='dinov2_vitl14_reg'
        net=torch.hub.load(str(LAB/'repos/dinov2'),name,pretrained=False,source='local')
        net.load_state_dict(torch.load(root/'dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True))
        self.models['image_cond_model']=net.eval()
        self.image_cond_model_transform=transforms.Compose([transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    TrellisImageTo3DPipeline._init_image_cond_model=init
    pipe=TrellisImageTo3DPipeline.from_pretrained(str(path))
    pipe.cuda()
    return pipe
def run(c,model):
    file=where(c)/'tre-native.pt'
    if file.is_file():return
    im=Image.open(X/c/'input.png').convert('RGBA')
    tic=time.monotonic()
    g=model.run(im,seed=42,formats=['gaussian'])['gaussian'][0]
    p=[z.detach().contiguous().cpu().float() for z in (g.get_xyz,g.get_rotation,g.get_scaling,g.get_opacity.flatten(),g.get_features.reshape(-1,3))]
    assert all(torch.isfinite(t).all() for t in p)
    tmp=file.with_suffix('.part');torch.save(p,tmp);tmp.replace(file)
    print('TRE',c,len(p[0]),time.monotonic()-tic,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    seed_all(42);model=build()
    for c in sys.argv[1:] or CASES:run(c,model)
