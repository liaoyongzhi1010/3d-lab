"""Read-only mid-resolution attention probes for the archived, fixed F model."""
from pathlib import Path
import json,sys,hashlib,time
import numpy as np
from PIL import Image
import torch
from suite import seed_all
from warm import preload

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def dump(p,x):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False))
    t.replace(p)

steps=list(range(3,36,4))
mid=[11,15,19,23]
views=read('regions.json')
base=Path('../inspect65/bases')
prior=Path('../inspect65/runs')
def grid_index(view,roi):
    l,t,w,h=roi
    z=np.arange(20)*16+8
    y,x=np.where(((z[:,None]>=t)&(z[:,None]<t+h))&((z[None,:]>=l)&(z[None,:]<l+w)))
    assert len(x)
    return (y+(view-1)//2*20)*40+x+((view-1)%2)*20
def to_view(x):
    return ((x//40)//20*2+(x%40)//20)*400+(x//40%20)*20+x%20

class Probe:
    # Capture projections from actual forward calls. Never replace the attention kernel.
    def __init__(self,p):
        self.net=p.unet.unet.unet
        self.layers=[]
        self.handles=[]
        for name,a in self.net.named_modules():
            if name.endswith('.attn1') and name.startswith(('down_blocks.1.','up_blocks.2.')):
                self.layers.append(name)
                j=len(self.layers)-1
                assert a.heads==10 and a.group_norm is None and getattr(a,'norm_q',None) is None and getattr(a,'norm_k',None) is None
                self.handles.extend([a.to_q.register_forward_hook(self.hook(j,a,True)),a.to_k.register_forward_hook(self.hook(j,a,False))])
        print('PROBE layers',self.layers,flush=True)
        assert len(self.layers)==5
    def start(self,i):
        self.count=[0]*5
        self.q={}
        self.regs=[(int(v),r) for v,r in views[i]['query'].items()]
        self.index=[grid_index(v,r) for v,r in self.regs]
        self.ind=torch.as_tensor(np.concatenate(self.index),device='cuda')
        self.w=torch.zeros((len(steps),5,len(self.index),3424),device='cuda')
        self.center=torch.zeros((len(self.ind),3424),device='cuda')
        self.checkpoint=None
    def hook(self,j,a,isq):
        def tap(module,args,out):
            if isq:
                if out.shape[1]!=2400:return
                self.q[j]=out
                return
            if out.shape[1]!=3424:return
            q=self.q.pop(j)
            s=self.count[j];self.count[j]+=1
            if s not in steps:return
            assert q.shape[0]==out.shape[0] and q.shape[0] in (1,2)
            # Last CFG row is the positive conditional row.
            self.checkpoint=[list(q.shape),list(out.shape),float(a.scale)]
            k=out[-1].view(3424,10,-1).transpose(0,1).transpose(1,2).float()
            u=q[-1].index_select(0,self.ind).reshape(len(self.ind),10,-1).transpose(0,1).float()
            a0=torch.cat([((p@k)*float(a.scale)).softmax(-1).mean(0) for p in u.split(96,dim=1)])
            if s in mid:self.center.add_(a0,alpha=1/(len(mid)*5))
            self.w[steps.index(s),j]=torch.stack([x.mean(0) for x in a0.split([len(t) for t in self.index],dim=0)])
        return tap
    def save(self,d):
        assert self.count==[36]*5
        z=self.w.cpu().numpy();center=self.center.cpu().numpy()
        assert np.allclose(z.sum(-1),1,atol=2e-5)
        for a,((v,roi),ix,c) in enumerate(zip(self.regs,self.index,np.split(center,np.cumsum([len(t) for t in self.index])[:-1]))):
            p=d/f'v{v}.npz'
            with p.open('wb') as f:np.savez_compressed(f,roi=roi,view=v,index=to_view(ix),raw=z[:,:,a].astype('e'),mid=c.astype('e'),steps=steps)
    def close(self):
        for h in self.handles:h.remove()
def run(i,n,p,probe):
    tag=f'{i}-{n}';b=base/i;r=prior/tag;d=Path('records')/tag
    d.mkdir(exist_ok=True,parents=True)
    done=d/'result.json'
    if done.exists():return
    old=read(r/'F.json')
    assert old['seed']==n and old['steps']==36 and old['rgb']==sha(r/'F.png') and old['reference']==sha(b/'reference.png') and old['depth']==sha(b/'raw.png')
    probe.start(i)
    p.unet.conditioning_scale=.75
    seed_all(n);t=time.monotonic()
    with torch.inference_mode():
        result=p(Image.open(b/'reference.png'),depth_image=Image.open(b/'raw.png').convert('RGBA'),num_inference_steps=36).images[0]
    rgb=np.array(result)
    gold=np.array(Image.open(r/'F.png'))
    diff=np.abs(rgb.astype(int)-gold.astype(int))
    if np.any(diff):result.save(d/'replay.png')
    probe.save(d)
    meta=dict(id=i,seed=n,rgb=old['rgb'],depth=old['depth'],reference=old['reference'],device=torch.cuda.get_device_name(),t=time.monotonic()-t,
        peak_mib=torch.cuda.max_memory_reserved()/1048576,steps=36,strength=.75,probe_steps=steps,middle=mid,layer=probe.layers,
        maximum=int(diff.max()),mae=diff.mean(),shape=probe.checkpoint,script=sha(__file__),sha={f.name:sha(f) for f in d.glob('v*.npz')})
    dump(done,meta);print('PROBED',tag,round(meta['t'],2),'max',meta['maximum'],'mae',round(meta['mae'],4),'MiB',meta['peak_mib'],probe.checkpoint,flush=True)
if __name__=='__main__':
    jobs=[(i,n) for i in (sys.argv[1:] or views) for n in [42,123,2026] if not (Path('records')/f'{i}-{n}'/'result.json').exists()]
    if jobs:
        pipe=preload(True);p=Probe(pipe)
        for i,n in jobs:run(i,n,pipe,p)
        p.close()
