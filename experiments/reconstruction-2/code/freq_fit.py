"""Frequency-separated targets, no reading of held photographs."""
import sys, hashlib, json, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch, cv2
import single_fit as f
import single_key as key
from gate import temporal
rep=f.root/'results/single15/review'
rep.mkdir(exist_ok=True,parents=True)
modes={'Low':(.5,0),'Detail':(.5,.25),'Strong':(.75,.25),'OnlyA':(0,0),'Raw':(.5,.5)}
sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def idx(test):
    return list(map(int,(rep.parent/'reports/chosen.txt').read_text().split())) if test else [4,0,1,3,5,7,8]
def maps(n,test):
    k,b,d,a,gen,held=f.paths(n,test)
    info=f.check(b,a,gen,held)
    out=f.folder(b)/'frequency'
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        assert json.loads((out/'complete.json').read_text())['sha']==sha
        return
    start=time.monotonic()
    frames={i:f.rgb(f.pcdir(b)/'video'/f'{i:02}.png') for i in gen[1:]}
    # gate.temporal expects BGR, pass BGR explicitly.
    for j,i in enumerate(gen[1:],1):
        A=f.rgb(b/'A'/f'{i:02}.png')
        V=frames[i]
        vis=np.load(d/f'{i:02}.npz')['visible']
        delta=np.median((A-V)[vis],axis=0).clip(-.12,.12)
        vid=np.clip(V+delta,0,1)
        c=np.mean([temporal(V[:,:,::-1],frames[gen[t]][:,:,::-1]) for t in (j-1,j+1) if 0<t<len(gen)],axis=0)
        blur=lambda x:cv2.GaussianBlur(x,(0,0),5.)
        low,coarse=blur(A),blur(vid)
        conf=np.sqrt(c[...,None])*np.exp(-((low-coarse).mean(2,keepdims=True)/.25)**2)
        np.savez(out/f'{i:02}.npz',low=low,diff=coarse-low,detail=(vid-coarse)*conf,full=vid)
    (out/'complete.json').write_text(json.dumps(dict(scene=k,sha=sha,seconds=time.monotonic()-start,hash=info['sha256_inputs'])))
    print('maps',k,flush=True)

def fit(n,test,tags):
    k,b,d,a,gen,held=f.paths(n,test)
    folder=f.folder(b)
    assert json.loads((folder/'frequency/complete.json').read_text())['sha']==sha
    if test:
        lock=json.loads((rep/'lock.json').read_text())
        assert lock['sha']==sha and tags==lock['groups']
    t=f.start('data',10500)
    z=np.load(folder/'key.npz')
    x,y,xyz,r=[z[g] for g in ('x','y','xyz','r')]
    N=len(x)
    original,report=torch.load,f.report
    data={}
    for i in gen[1:]:
        with np.load(folder/'frequency'/f'{i:02}.npz') as v:
            data[i]=[f.tensor(v[name]) for name in ('low','diff','detail','full')]
    print('setup',k,time.monotonic()-t,flush=True)
    for tag in tags:
        if (folder/(tag+'_50')/'stats.json').exists():continue
        lo,hi=modes[tag]
        def target(i):
            base,diff,detail,vid=data[i]
            if tag=='Raw':return ((base+vid)*.5).clamp(0,1)
            return (base+lo*diff+hi*detail).clamp(0,1)
        init=target(gen[-1]).permute(1,2,0).cpu().numpy()[y,x]
        extra=dict(xyz=xyz,opacity=np.full((N,1),key.spec()['alpha']),scaling=np.full((N,3),r),
            rotation=np.tile([1.,0,0,0],(N,1)),features_dc=((init-.5)/.28209479177387814)[:,None,:],
            features_rest=np.zeros((N,3,3)))
        def both(file,*args,**kw):
            pc=original(file,*args,**kw)
            if file==b/'layers.pt':
                return {j:torch.cat([v,torch.as_tensor(extra[j],device=v.device,dtype=v.dtype)],dim=0) for j,v in pc.items()}
            return pc
        order=iter(gen[1:])
        def supervise(g,lam,arrays):
            i=next(order)
            A,V,_,vis,new,src,_=arrays
            assert g==tag and lam==.5
            return torch.where(new,target(i),A)
        def log(t,path,**kw):
            kw.update(added=N,frequency_sha=sha)
            report(t,path,**kw)
        with patch.object(torch,'load',both),patch.object(f,'supervise',supervise),patch.object(f,'report',log):
            f.run(n,test,[tag+'_50'])
if __name__=='__main__':
    op,split,*tags=sys.argv[1:]
    test=split=='test'
    for n in idx(test):
        if op=='maps':maps(n,test)
        elif op=='fit':fit(n,test,tags)
        else:raise ValueError(op)
