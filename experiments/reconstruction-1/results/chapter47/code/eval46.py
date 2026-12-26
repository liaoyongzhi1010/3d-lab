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
from real37_eval import mask,cv2
from pipeline import cameras
from pathlib import Path

@torch.no_grad()
def evaluate(m,l,d,key):
    src=Path(os.environ['PREV'])/d.name
    if d.name.startswith('T10'):src=Path(os.environ['OLD'])/'seat'/d.name
    assert read(src/'GT.json')['rgb']==sha(src/'GT.png')
    target=read(d/(key+'.json'))
    inp=d/(key+'.png')
    assert target['rgb']==sha(inp)
    assert target['reference']==sha(src/'reference.png')
    assert target['input']==sha(src/'input.png')
    assert target['seed']==read(src/'source.json')['seed']
    gt=tensor(src/'GT.png')
    x=tensor(inp)
    ps=l(x,gt).flatten()
    z=resize(x)
    pair=torch.stack((z,torch.roll(z,-1,0)),1)
    scores=[];overlap=[]
    for b in pair.split(2):
        s,h=m(images=b,return_overlap_mask=True)
        scores.extend(s.flatten().tolist());overlap.extend(h.float().flatten(1).mean(1).tolist())
    assert len(scores)==len(ps)==len(overlap)==6 and min(overlap)>0
    truth=grid(src/'gt-mask.png')[...,0]>0
    views=[]
    ex=None
    if read(src/'source.json')['object'] in ('wave','reach','salute'):
        from ch42_check import exposed
        ex=exposed(src,truth)
    for j,img in enumerate(grid(inp)):
        a=mask(img);t=truth[j]
        n,comp,stats,_=cv2.connectedComponentsWithStats(a.astype('uint8'),connectivity=8)
        main=comp==(stats[1:,4].argmax()+1)
        row=dict(v=j+1,next=(j+1)%6+1,met3r=scores[j],overlap=overlap[j],lpips=ps[j].item(),
                    iou=float((a&t).sum()/(a|t).sum()),pieces=n-1)
        if ex is not None:row.update(visible=int(ex[j].sum()),attached=int((ex[j]&main).sum()))
        views.append(row)
    means={k:float(np.mean([v[k] for v in views])) for k in ('met3r','lpips','overlap','iou')}
    assert np.isfinite(list(means.values())).all()
    dump(d/('measure_'+key+'.json'),dict(case=d.name,key=key,sha=sha(inp),gt=sha(src/'GT.png'),means=means,views=views))
    prev=means if key in 'AB' else read((Path(os.environ['OLD'])/d.name if d.name.startswith('T10') else src)/'measure_B.json')['means']
    print(d.name,key,*[round(means[k]-prev[k],5) for k in ('met3r','lpips','overlap')],flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    todo=[(D/c,arm) for c in sys.argv[2:] for arm in sys.argv[1]]
    end=time.monotonic()+2400
    while torch.cuda.mem_get_info()[0]<6800*1024**2:
        if time.monotonic()>end:raise RuntimeError("Low GPU memory")
        time.sleep(4)
    models=build()
    from quality46 import evaluate as eval_lpips
    while todo:
        for d,key in todo[:]:
            if not (d/(key+'.json')).is_file():continue
            if not (d/('measure_'+key+'.json')).is_file():evaluate(*models,d,key)
            if not (d/('quality_'+key+'.json')).is_file():
                with torch.no_grad():eval_lpips(models[1],d,[key])
            todo.remove((d,key))
        if time.monotonic()>end:raise RuntimeError(todo)
        if todo:time.sleep(3)
