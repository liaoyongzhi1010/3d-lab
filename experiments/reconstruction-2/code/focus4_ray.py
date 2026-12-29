"""Use new support only on rays consistent with the source visibility or observed colour."""
from focus4_area import *
def select(d):
    m=np.load(d/'24.npz')
    q=np.load(d/'front4.npz')
    W,U,w=field(d)
    conf=smooth(m['stable'].astype('f')/255,6)
    risk=smooth(np.clip(q['sd']/q['mu'].clip(.1),0,.28),9)
    # Video edges supported by a patch, including both sides of the same edge.
    grad=smooth(edge(U),6)
    score=np.clip((grad-.012)/.015,0,1)*np.clip((risk-.035)/.045,0,1)*np.clip((conf-.42)/.25,0,1)
    support=smooth(cv2.dilate(score,np.ones((13,13),'uint8')),3)
    return W,U,support
def clean(W):
    # Dampen small periodic variations away from edges.
    flat=np.clip((.019-edge(W))/.014,0,1)
    return W+(smooth(W,1.25)-W)*flat[...,None]
@torch.no_grad()
def source_checked(pc,d,K,T,rgb,weight):
    src=prev/'init'/d.name
    K0=np.load(d/'cameras.npz')['K'][0]
    Z=gpu(source_depth(src))
    color=gpu(f.rgb(src/'wide.png'))
    q=np.load(d/'front4.npz')
    mu,sd=q['mu'],q['sd']
    y,x=np.where((weight>.15)&(mu>.1))
    rays=gpu(np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T)
    z=gpu(smooth(np.maximum(.74*mu,.96*mu-sd),2)[y,x])
    direction=rays@gpu(T[:3,:3])
    C=gpu(-T[:3,:3].T@T[:3,3])
    best=z.new_full(z.shape,100)
    chosen=z.clone()
    diff=z.new_zeros(z.shape)
    for a in (1.,.98,1.02,.95,.90,.84,.77,.70):
        xyz=C+direction*(z*a)[:,None]
        uv=xyz@gpu(K0).T
        u,v=(uv[:,:2]/uv[:,2:].clamp_min(.01)).unbind(-1)
        off=(u< -30)|(u>=542)|(v< -2)|(v>=322)
        xx=(u+28).long().clamp(0,567)
        yy=v.long().clamp(0,319)
        behind=xyz[:,2]>Z[yy,xx]*1.05
        err=(gpu(rgb[y,x])-color[yy,xx]).abs().mean(-1)
        err=torch.where(off|behind,0.,err)
        cost=err+.18*abs(1-a)
        use=cost<best
        chosen=torch.where(use,z*a,chosen)
        diff=torch.where(use,err,diff)
        best=cost.minimum(best)
    valid=diff<.085
    depth=chosen[valid]
    coords=C+direction[valid]*depth[:,None],depth,gpu(x).long()[valid],gpu(y).long()[valid]
    extra=insert(pc,coords,rgb,K)
    extra['opacity'][len(pc['xyz']):,0]*=(1-diff[valid]/.10)*gpu(weight[y,x])[valid]
    return extra
def make(d,pc,K,T,g):
    W,U,w=select(d)
    V=np.clip(U-.78*smooth(U-W,11),0,1)
    prior=clean(W)
    if g=='AtRest':w*=0
    if g=='EdgeRay':pc=source_checked(pc,d,K,T,V,w)
    return pc,prior+w[...,None]*(V-prior),w
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:fit(r,g,make,steps=60,version=__file__,rate=.10)

