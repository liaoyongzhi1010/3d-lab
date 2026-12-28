"""Independent side-strip ablation on frozen original A, B and T. No target photos."""
from width_source import padded
assert padded
from width_masks import out,root,rep,idx,camera,f
import torch,numpy as np,time,sys,json,hashlib
from pathlib import Path
groups=['SideA','SideB','SideT']
sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
@torch.no_grad()
def render(n,test):
    k,b,d,a,gen,held=f.paths(n,test)
    loc=out/k
    K,T=a['K'],a['T']
    f.check(b,a,gen,held)
    f.start('prepare',6500)
    dep=np.load(loc/'wide_depth.npy')
    y,x=np.where((np.indices(dep.shape)[1]<28)|(np.indices(dep.shape)[1]>=540))
    rays=np.stack((x-28+.5,y+.5,np.ones_like(x)),1)@np.linalg.inv(K[0]).T
    z=dep[y,x]
    cloud=rays*z[:,None]
    color=f.rgb(loc/'wide.png')[y,x]
    r=.58*z/(K[0,0,0]*K[0,1,1])**.5
    count=len(x)
    assert count==17920
    add=dict(xyz=cloud,opacity=np.full((count,1),.95),scaling=np.repeat(r[:,None],3,axis=1),
        rotation=np.tile([1.,0,0,0],(count,1)),features_dc=((color-.5)/.28209479177387814)[:,None,:],features_rest=np.zeros((count,3,3)))
    paths=[b/'layers.pt',b/'single'/('B_60' if test else 'B_32')/'final.pt',b/'single/KTarget_60/final.pt']
    for g,p in zip(groups,paths):
        dst=loc/g
        dst.mkdir(exist_ok=True)
        if (dst/'stats.json').exists():continue
        t=f.start(g,6500)
        old=torch.load(p,map_location='cuda',weights_only=True)
        pc={name:torch.cat([v,torch.as_tensor(add[name],device=v.device,dtype=v.dtype)]) for name,v in old.items()}
        for i in [0,gen[-1]]+held:
            f.save(f.render(pc,K[i],T[i]),dst/f'{i:02}.png')
        for i,ki,ti in camera(k,test):
            f.save(f.render(pc,ki,ti),dst/f'{i:02}.png')
        torch.save({j:v.cpu() for j,v in pc.items()},dst/'final.pt')
        f.report(t,dst/'stats.json',scene=k,group=g,steps=0,added=count,count=len(pc['xyz']),sha=sha)
if __name__=='__main__':
    test=sys.argv[2]=='test'
    if sys.argv[1]=='render':
        for n in idx(test):render(n,test)
    else:
        import width_eval as ev
        ev.score(test,groups,'side_'+sys.argv[2])
