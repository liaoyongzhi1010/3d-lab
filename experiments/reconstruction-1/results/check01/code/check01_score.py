"""MEt3R on six unmodified unconditioned RGB tiles. No GT or perceptual loss."""
from check01_replay import *
LAB=Path(os.getenv("LAB","/home/3d-lab"))
def grid(p):return np.array(Image.open(p).convert("RGB")).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
import torch
from torch.nn import functional as F
def build():
    from met3r import MEt3R
    import importlib
    met=importlib.import_module('met3r.met3r')
    met.backbone_to_weights['mast3r']=str(LAB/'checkpoints/MASt3R41')
    load=torch.hub.load
    def offline(name,*args,**kw):
        repo={'mhamilton723/FeatUp':'FeatUp','facebookresearch/dino:main':'dino'}[name]
        return load(str(LAB/'repos'/repo),*args,source='local',**kw)
    try:
        torch.hub.load=offline
        m=MEt3R(img_size=256,use_norm=True,backbone='mast3r',feature_backbone='dino16',
                upsampler='featup',distance='cosine',freeze=True).cuda().eval()
    finally:torch.hub.load=load
    return m
def tensor(p):return torch.from_numpy(grid(p).copy()).permute(0,3,1,2).cuda().float()/127.5-1
def resize(x):return F.interpolate(x,(256,256),mode='bilinear',align_corners=False,antialias=True)

@torch.no_grad()
def measure(m,d):
    p=d/'views.png'
    assert sha(p)==json.loads((d/'record.json').read_text())['sha']
    z=resize(tensor(p));pair=torch.stack((z,torch.roll(z,-1,0)),1)
    scores=[];overlap=[]
    for b in pair.split(2):
        s,h=m(images=b,return_overlap_mask=True)
        scores.extend(s.flatten().tolist());overlap.extend(h.float().flatten(1).mean(1).tolist())
    assert len(scores)==len(overlap)==6 and min(overlap)>0 and np.isfinite(scores).all()
    return dict(ID=d.name,sha=sha(p),pairs=[dict(v=i+1,next=(i+1)%6+1,met3r=scores[i],overlap=overlap[i]) for i in range(6)],met3r=float(np.mean(scores)),overlap=float(np.mean(overlap)))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,default=Path('scores'))
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    m=build()
    for d in a.case:
        target=a.out/(d.name+'.json')
        if target.is_file() and json.loads(target.read_text())['sha']==sha(d/'views.png'):continue
        r=measure(m,d);tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(target)
        print(d.name,r['met3r'],r['overlap'],flush=True)
