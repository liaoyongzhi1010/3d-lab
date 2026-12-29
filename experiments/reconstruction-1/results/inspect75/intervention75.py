"""Single frozen self-attention layer. No labels, categories or GT in the update."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
from PIL import Image
import torch
from warm import preload
from suite import seed_all

ORDER=['H05','H01','H19','X082','N24','X162']
SEEDS=[123,42,2026]
LAYER='up_blocks.2.attentions.2.transformer_blocks.0.attn1'
STRENGTH=.50
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=1,allow_nan=False))
    tmp.replace(p)
def to_canvas(x):
    v=x//400
    return (v//2*20+(x%400)//20)*40+v%2*20+x%20

def mapping(i,b,arm):
    g=np.load(Path('geo',i+'-20.npz'))
    xy=g['xy'][:,:6];st=g['state'];fg=g['fg']
    assert int(g['ref_size'])==32 and arm in ('C','O')
    m=read(Path('geo',i+'.json'))
    assert m['reference']==sha(b/'reference.png') and m['depth']==sha(b/'raw.png')
    ix=np.where(fg & ((st[:,6]==-1) if arm=='O' else True))[0]
    src=np.where(fg)[0]
    views=src//400
    uv=np.stack([src%20,(src%400)//20],-1)
    valid=(ix[:,None]//400!=views[None]) & (((xy[ix][:,views]-uv[None])**2).sum(-1)<=1.5**2)
    if arm=='O':valid &= st[ix][:,views]==1
    use=valid.any(1);ix=ix[use];valid=valid[use]
    allowed=np.zeros((len(ix),2400),dtype=bool)
    allowed[:,to_canvas(src)]=valid
    alpha=Image.open(b/'reference.png').convert('RGBA').getchannel('A')
    mask=np.asarray(alpha.resize((32,32),Image.Resampling.BOX)).ravel()>127
    assert mask.any() and np.all(allowed.any(1))
    assert not np.any(allowed[np.arange(len(ix)),to_canvas(ix)])
    return [torch.as_tensor(t,device='cuda') for t in (to_canvas(ix),allowed,mask)]

class Route:
    def __init__(self,pipe):
        layer=dict(pipe.unet.unet.unet.named_modules())[LAYER]
        assert layer.heads==10 and abs(layer.scale-.125)<1e-8
        self.handles=[p.register_forward_hook(self.tap(key)) for p,key in ((layer.to_q,'q'),(layer.to_k,'k'),(layer.to_v,'v'))]
        self.handles.append(layer.to_out[0].register_forward_pre_hook(self.edit))
    def start(self,i,b,arm):
        self.ix,self.dst,self.mask=mapping(i,b,arm)
        self.trace=[];self.s=-1;self.mem={}
    def tap(self,key):
        def hook(mod,args,x):
            if key=='q':
                self.mem.clear()
                if x.shape[1]!=2400:return
                self.s+=1
            if 7<=self.s<=26 and x.shape[1]==(2400 if key=='q' else 3424):
                self.mem[key]=x[-1].view(x.shape[1],10,64).transpose(0,1)
        return hook
    def edit(self,mod,args):
        h=args[0]
        if h.shape[1]!=2400 or not 7<=self.s<=26 or not len(self.ix):return
        assert h.shape[0]==2 and set(self.mem)=={'q','k','v'}
        q=self.mem['q'].index_select(1,self.ix).float()
        k=self.mem['k'].float()
        v=self.mem['v'].float()
        a=(q@k.transpose(1,2)*.125).softmax(-1)
        ref=a[:,:,2400:]*self.mask
        take=STRENGTH*torch.relu(ref-ref.sum(-1,keepdim=True)/self.mask.sum())
        dst=a[:,:,:2400]*self.dst
        norm=dst.sum(-1,keepdim=True)
        take=take*(norm>1e-10)
        give=dst*(take.sum(-1,keepdim=True)/norm.clamp_min(1e-10))
        diff=give@v[:,:2400]-take@v[:,2400:]
        # Keep native SDPA for every row. Only add the change induced by the mass transfer.
        updated=h.clone()
        updated[-1,self.ix]=(h[-1,self.ix].float()+diff.transpose(0,1).reshape(len(self.ix),640)).to(h.dtype)
        self.trace.append(torch.stack([take.sum(-1).mean(),(give.sum(-1)-take.sum(-1)).abs().max(),diff.square().mean().sqrt()]))
        return (updated,)
    def finish(self):
        assert self.s==35
        if not len(self.ix):return []
        vals=torch.stack(self.trace).cpu().numpy()
        assert vals.shape==(20,3) and np.isfinite(vals).all() and vals[:,1].max()<1e-5
        return vals.tolist()

def run(pipe,route,i,n,arm,d):
    b=Path('../inspect65/bases')/i
    f=Path('../inspect65/runs')/f'{i}-{n}'
    meta=read(f/'F.json')
    assert meta['steps']==36 and meta['seed']==n and meta['arm']=='F'
    assert meta['depth']==sha(b/'raw.png') and meta['reference']==sha(b/'reference.png')
    d.mkdir(exist_ok=True,parents=True)
    pipe.unet.conditioning_scale=.75
    route.start(i,b,arm)
    seed_all(n);t=time.monotonic()
    with torch.inference_mode():
        im=pipe(Image.open(b/'reference.png'),depth_image=Image.open(b/'raw.png').convert('RGBA'),num_inference_steps=36).images[0]
    trace=route.finish()
    assert im.size==(640,960)
    im.save(d/'rgb.png')
    info=dict(id=i,seed=n,arm=arm,rgb=sha(d/'rgb.png'),depth=meta['depth'],reference=meta['reference'],steps=36,strength=.75,rate=STRENGTH,
        layer=LAYER,start=7,end=26,queries=len(route.ix),mass_trace=trace,script=sha(__file__),geometry=sha(Path('geo',i+'-20.npz')),
        seconds=round(time.monotonic()-t,2),device=torch.cuda.get_device_name(),peak_mib=torch.cuda.max_memory_reserved()/1048576)
    dump(d/'meta.json',info)
    print('GENERATED',d.name,info['seconds'],'queries',len(route.ix),'mass',round(np.mean(trace,axis=0)[0],5) if trace else 0,flush=True)
if __name__=='__main__':
    work=[]
    for n in SEEDS:
        for i in (ORDER if n!=42 else ['H01','H05','H19','X082','N24','X162']):
            for a in 'CO':
                d=Path('runs')/f'{i}-{n}-{a}'
                if not (d/'meta.json').exists():work.append((i,n,a,d))
    if work:
        pipe=preload(True);route=Route(pipe)
        for t in work:run(pipe,route,*t)
