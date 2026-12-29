"""Extend the scene at locations hidden or out of the frame of the real camera."""
from focus4_fit import *
from detail20_anchor import attenuate
def geom(d,K,T):
    z=np.load(d/'generated_z.npy')
    y,x=np.mgrid[:320,:512]
    p=(np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(K).T*z[...,None]-T[:3,3])@T[:3,:3]
    K0=np.load(d/'cameras.npz')['K'][0]
    q=p@K0.T
    u,v=(q[...,:2]/q[...,2:].clip(.01)).transpose(2,0,1)
    z0=source_depth(prev/'init'/d.name)
    off=(u< -29)|(u>541)|(v< -1)|(v>321)
    hidden=q[...,2]>1.08*z0[np.clip(v.astype(int),0,319),np.clip((u+28).astype(int),0,567)]
    return z,p,off,hidden,z0,K0
def candidate(d,K,T):
    z,p,off,hidden,z0,K0=geom(d,K,T)
    m=np.load(d/'24.npz')
    v=m['U'].astype('f')/255
    W=m['W'].astype('f')/255
    new=m['reg']==2
    allowed=off|(hidden&(m['reg']!=0))
    support=(smooth(allowed.astype('f'),2)>.52)&allowed
    stable=smooth(m['stable'].astype('f')/255,4)
    return z,p,off,support,W,v,new,stable,z0,K0
@torch.no_grad()
def build(d,pc,K,T,g):
    z,p,off,support,W,v,new,stable,z0,K0=candidate(d,K,T)
    if g=='Boundary':support&=new
    active=support&(stable>.35)
    w=smooth(active.astype('f'),1.6)
    if g!='OnlyFit':
        if g!='NoCut':pc=attenuate(pc,K,T,K0,z0,w)
        y,x=np.where(active)
        coords=gpu(p[y,x]),gpu(z[y,x]),gpu(x).long(),gpu(y).long()
        pc=insert(pc,coords,v,K)
    t=W+(v-W)*w[...,None]
    return pc,t,w
@torch.no_grad()
def without(r,g):
    d,src,old,K,T,_=setup(r)
    name='F4'+g
    n=json.loads((d/'ready.json').read_text())['n_gaussians']
    pc=torch.load(d/(name+'.pt'),map_location='cuda',weights_only=True)
    if len(pc['xyz'])==n:return
    for j in [0,24,25]:
        a={k:v[:n].contiguous() for k,v in pc.items()}
        f.save(f.render(a,K[j],T[j]),d/f'{name}_omit_{j}.png')
        f.save(f.render({k:v[n:].contiguous() for k,v in pc.items()},K[j],T[j]),d/f'{name}_added_{j}.png')
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:
            fit(r,g,build,steps=64,version=__file__,rate=.18)
            without(r,g)

