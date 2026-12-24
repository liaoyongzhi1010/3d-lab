"""Official MEt3R and LPIPS; direct local paths for frozen upstream code and weights."""
from mv41_base import *
import torch
from torch.nn import functional as F
def build():
    from met3r import MEt3R
    import importlib,lpips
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
    l=lpips.LPIPS(net='alex',version='0.1',verbose=False).cuda().eval()
    return m,l
def tensor(p):return torch.from_numpy(grid(p).copy()).permute(0,3,1,2).cuda().float()/127.5-1
def resize(x):return F.interpolate(x,(256,256),mode='bilinear',align_corners=False,antialias=True)
@torch.no_grad()
def probe():
    print(torch.cuda.get_device_name(),flush=True)
    m,l=build()
    t=tensor(D/'T34/A42.png')
    z=resize(t)
    a,b=m(images=z[torch.tensor([[0,0],[0,1]])],return_overlap_mask=True)
    print('score',a.tolist(),b.shape,l(t[:1],t[:1]).item(),flush=True)
    print(torch.cuda.max_memory_allocated()/1.e9)
@torch.no_grad()
def score(m,l,c,key):
    d=D/c;inp=d/(key+'.png')
    assert sha(inp)==read(inp.with_suffix('.json'))['rgb']
    gt=tensor(d/'GT.png')
    x=tensor(inp)
    ps=l(x,gt).flatten()
    z=resize(x)
    # Ordered ring. Every angle participates once as a source and once as a target.
    pair=torch.stack((z,torch.roll(z,-1,0)),1)
    scores=[];overlap=[]
    for b in pair.split(2):
        s,h=m(images=b,return_overlap_mask=True)
        scores.extend(s.flatten().tolist());overlap.extend(h.float().flatten(1).mean(1).tolist())
    assert len(scores)==len(ps)==len(overlap)==6 and min(overlap)>0
    from real37_eval import mask,agreement
    from depth34_eval import ssim
    xx=grid(inp);yy=grid(d/'GT.png')
    masks=[mask(u) for u in xx]
    if not all(u.any() for u in masks):raise ValueError((c,key,'empty'))
    diag,panel=agreement(masks)
    Image.fromarray(panel).save(d/(key+"-support.png"))
    views=[]
    for i in range(6):
        v=mask(yy[i])
        views.append(dict(v=i+1,next=(i+1)%6+1,met3r=scores[i],overlap=overlap[i],lpips=ps[i].item(),
                           ssim=float(ssim(xx[i],yy[i],v)),unsupported=diag[i]['err1'],wide=diag[i]['err3'],relaxed=diag[i]['err1_relaxed'],iou=float((v&masks[i]).sum()/(v|masks[i]).sum())))
    means={k:float(np.mean([v[k] for v in views])) for k in ['met3r','overlap','lpips','ssim','unsupported','wide','relaxed','iou']}
    assert all(np.isfinite(list(means.values())))
    dump(d/('measure_'+key+'.json'),dict(case=c,key=key,sha=sha(inp),gt=sha(d/'GT.png'),means=means,views=views))
    print('METRIC',c,key,*[round(means[k],5) for k in ['met3r','lpips','unsupported']],flush=True)

def depth_eval(d):
    target=[mask(t) for t in grid(d/'GT.png')]
    out={}
    for key in ('raw','opt'):
        with np.load(d/(key+'.npz')) as z:
            iou=[float((a&b).sum()/(a|b).sum()) for a,b in zip(z['mask'],target)]
        out[key]=dict(iou=iou,mean=float(np.mean(iou)))
    dump(d/'depth_check.json',out)
if __name__=='__main__':
    from real37_eval import mask
    models=build()
    queue=[(D/c,arm) for c in sys.argv[2:] for arm in sys.argv[1].split(',')]
    end=time.monotonic()+1550
    while queue:
        for d,arm in queue[:]:
            if not (d/(arm+'.json')).exists() or not (d/'GT.json').exists():continue
            if (d/'fit.json').is_file() and not (d/'depth_check.json').exists():depth_eval(d)
            assert sha(d/'GT.png')==read(d/'GT.json')['rgb']
            if not (d/('measure_'+arm+'.json')).exists():score(*models,d.name,arm)
            queue.remove((d,arm))
        if queue:
            if time.monotonic()>end:raise RuntimeError(queue)
            time.sleep(5)
