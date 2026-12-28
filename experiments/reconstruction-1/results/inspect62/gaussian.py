"""Frozen, source-only Gaussian proposal and source registration. Shared files stay read-only."""
import os,sys,time,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from torchvision import transforms
from guard import unsafe
repo=Path('/home/3d-lab')
base=repo/'checkpoints/TRELLIS-image-large'
path=repo/'envs/depth35/gaussian_only'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
os.environ.update(ATTN_BACKEND='xformers',SPCONV_ALGO='native',XFORMERS_DISABLED='1')
sys.path.insert(0,str(path))
def model():
    from trellis.pipelines import TrellisImageTo3DPipeline
    def init(self,name):
        assert name=='dinov2_vitl14_reg'
        net=torch.hub.load(str(repo/'repos/dinov2'),name,pretrained=False,source='local')
        net.load_state_dict(torch.load(base/'dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True))
        self.models['image_cond_model']=net.eval()
        self.image_cond_model_transform=transforms.Compose([transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    TrellisImageTo3DPipeline._init_image_cond_model=init
    pipe=TrellisImageTo3DPipeline.from_pretrained(str(path/'model'))
    return pipe
def jobs(ids):
    for i in ids:
        d=Path('cases')/i
        if not (d/'gaussian.json').exists():yield i,d
@torch.no_grad()
def sample(pipe,i,d):
    import depth35_core,depth35_align
    depth35_core.X=Path('cases')
    start=time.monotonic()
    fn=d/'input.png'
    assert json.loads((d/'source.json').read_text())['sha']['input']==sha(fn)
    tmp=d/'native.pt'
    if not tmp.exists():
        result=pipe.run(Image.open(fn).convert('RGBA'),seed=42,formats=['gaussian'])
        g=result['gaussian'][0]
        raw=[z.detach().contiguous().cpu().float() for z in (g.get_xyz,g.get_rotation,g.get_scaling,g.get_opacity.flatten(),g.get_features.reshape(-1,3))]
        assert all(torch.isfinite(t).all() for t in raw)
        torch.save(raw,d/'native.tmp');(d/'native.tmp').replace(tmp)
        del g,result
    p,q,s,o,sh=torch.load(tmp,weights_only=True,map_location='cuda')
    ok=o>=1./255
    cloud=[a[ok].contiguous() for a in (p,q,s,o,(sh*.2820947918+.5).clamp(0,1))]
    loss,pose=depth35_align.register(i,cloud)
    a,b,scale,_,u,v=pose
    R=Rotation.from_euler('zy',[a,b],degrees=True)
    p,q,s,o,col=[a.cpu().numpy() for a in cloud]
    q2=(R*Rotation.from_quat(q[:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
    p2=R.apply(p)*scale+[0.,u,v]
    np.savez(d/'scene.npz',p=p2.astype('f'),q=q2.astype('f'),s=(s*scale).astype('f'),o=o,c=col)
    record=dict(id=i,model='TRELLIS-image-large',seed=42,src=sha(fn),native=sha(tmp),archive=sha(d/'scene.npz'),loss=float(loss),pose=[float(v) for v in pose],seconds=time.monotonic()-start,points=len(p))
    (d/'gaussian.tmp').write_text(json.dumps(record,indent=2)+'\n')
    (d/'gaussian.tmp').replace(d/'gaussian.json')
    print('READY',i,round(loss,4),round(record['seconds'],2))
def main():
    ids=sys.argv[1:] or json.loads(Path('ids.json').read_text())
    if not list(jobs(ids)):return
    pipe=model()
    print('Model on CPU')
    while unsafe():time.sleep(1.)
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.265)
    pipe.cuda()
    for i,d in jobs(ids):
        sample(pipe,i,d)
        torch.cuda.empty_cache()
    print('Peak',torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':main()
