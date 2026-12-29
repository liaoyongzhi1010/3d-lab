"""Replay the unchanged O sampler. A read-only hook measures local weight before/after routing.
No labels are used for the update. The hook uses the same Q,K for the two readings.
"""
from intervention75 import *
from probe75 import grid_index
from collections import defaultdict

def window(r):
    x,y,w,h=r;e=np.arange(32)*10
    def frac(x,w):return np.clip(np.minimum(e+10,x+w)-np.maximum(e,x),0,10)/10
    return np.outer(frac(y,h),frac(x,w)).ravel().astype('f')
class Audit:
    def __init__(self,pipe,route):
        self.route=route
        layer=dict(pipe.unet.unet.unet.named_modules())[LAYER]
        self.handle=layer.to_out[0].register_forward_pre_hook(self.observe)
    def start(self,i):
        cfg=read('regions.json')[i]
        self.views={s:torch.as_tensor(grid_index(int(s),r),device='cuda') for s,r in cfg['query'].items()}
        self.window=torch.as_tensor(window(cfg['ref']),device='cuda')
        self.log=defaultdict(list)
    def observe(self,module,args):
        rt=self.route
        if args[0].shape[1]!=2400 or rt.s not in (11,15,19,23):return
        for view,ind in self.views.items():
            passed=torch.isin(ind,rt.ix)
            # Read-only formula using the actual Q,K of the O trajectory.
            q=rt.mem['q'].index_select(1,ind).float()
            k=rt.mem['k'].float()
            a=(q@k.transpose(1,2)*.125).softmax(-1)
            p=a[:,:,2400:]
            masked=p*rt.mask
            take=STRENGTH*torch.relu(masked-masked.sum(-1,keepdim=True)/rt.mask.sum())
            dest=torch.zeros((len(ind),2400),device='cuda',dtype=torch.bool)
            dest[passed]=rt.dst[(ind[passed,None]==rt.ix[None]).int().argmax(-1)]
            take*=(a[:,:,:2400]*dest).sum(-1,keepdim=True)>1e-10
            # Reference key mass after redistribution: destinations are all in generated views.
            before=(p*self.window).sum(-1)
            after=((p-take)*self.window).sum(-1)
            self.log[view].append([rt.s,len(ind),int(passed.sum()),float(before.mean()*100),float(after.mean()*100)])
    def finish(self,i,n,d):
        original=Path('runs')/f'{i}-{n}-O'
        diff=np.abs(np.asarray(Image.open(original/'rgb.png'),dtype='i')-np.asarray(Image.open(d/'rgb.png'),dtype='i'))
        assert all(len(rows)==4 for rows in self.log.values()) and len(self.log)==2
        result=dict(id=i,seed=n,maximum=int(diff.max()),mae=float(diff.mean()),replay=sha(d/'rgb.png'),original=sha(original/'rgb.png'),rows=self.log,
                    columns=['step','queries','eligible','before_percent','after_percent'],script=sha(__file__))
        dump(d/'proof.json',result);print('CHECK',i,n,result['maximum'],flush=True)
if __name__=='__main__':
    tasks=[(i,n,Path('checks')/f'{i}-{n}') for i,n in [('H05',123),('H01',42),('H19',42)] if not (Path('checks')/f'{i}-{n}'/'proof.json').exists()]
    if tasks:
        pipe=preload(True);route=Route(pipe);check=Audit(pipe,route)
        for i,n,d in tasks:
            check.start(i);run(pipe,route,i,n,'O',d);check.finish(i,n,d)
