"""Spatial support from a patch around stable video edges, independent of region labels at an individual pixel."""
from focus4_fit import *
def field(d):
    m=np.load(d/'24.npz')
    W=m['W'].astype('f')/255
    U=m['U'].astype('f')/255
    conf=smooth(m['stable'].astype('f')/255,5)
    # Find stable, crisp details relative to a washed out or duplicated edge.
    def details(a):
        gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        return smooth(abs(gray-smooth(gray,1.2)),4)
    a,b=details(W),details(U)
    q=np.load(d/'front4.npz')
    amb=smooth(np.clip(q['sd']/q['mu'].clip(.1),0,.3),6)
    seed=(b>.009)&(b>1.12*a)&(conf>.55)&((amb>.035)|(smooth((m['reg']!=0).astype('f'),7)>.45))
    patch=cv2.dilate(seed.astype('f'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29)))
    w=smooth(patch,3)*np.clip((conf-.30)/.30,0,1)
    return W,U,w
@torch.no_grad()
def layer(pc,d,K,T,t,w):
    q=np.load(d/'front4.npz')
    mu,sd=q['mu'],q['sd']
    z=smooth(np.maximum(.72*mu,.93*mu-1.25*sd),2)
    y,x=np.where((w>.20)&(z>.1))
    rays=gpu(np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T)
    depth=gpu(z[y,x])
    xyz=(rays*depth[:,None]-gpu(T[:3,3]))@gpu(T[:3,:3])
    return insert(pc,(xyz,depth,gpu(x).long(),gpu(y).long()),t,K)
def area(d,pc,K,T,g):
    W,U,w=field(d)
    # Retain mean local colours, use one coherent luminance edge.
    v=(U-.85*smooth(U-W,10)).clip(0,1)
    t=W+w[...,None]*(v-W)
    if g=='Clear':pc=layer(pc,d,K,T,t,w)
    if g=='Mild':
        w=.45*w
        t=W+w[...,None]*(v-W)
    if g=='Calm':
        t=smooth(W,1.1)
        w*=0
    return pc,t,w
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:fit(r,g,area,steps=64,version=__file__,rate=.14)

