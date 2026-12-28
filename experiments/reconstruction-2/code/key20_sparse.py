"""Development study on whether transferring supported contours can improve the tradeoff."""
from key20_edges import *
digest_sparse=hashlib.sha256(Path(__file__).read_bytes()+ecd.encode()).hexdigest()
sparse={'Concur':(.22,.5,1.1,1.),'Paired':(.22,.5,.8,1.),'Close':(.22,.60,1.,1.8),
        'Firm':(.22,.60,1.,.8),'Stroke':(.22,.30,1.,1.),'Thin':(.22,.30,1.,.5),
        'Broad':(.22,.75,1.,2.),'Calibrated':(.22,.75,.65,1.5)}
def grad(x,s):
    l=cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(0,0),s)
    return np.stack([cv2.Sobel(l,cv2.CV_32F,1,0),cv2.Sobel(l,cv2.CV_32F,0,1)],-1)
def vote(R,U,F,A,need,m,src,cfg):
    b,cut,amplitude,radius=cfg
    B=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
    prior=cv2.GaussianBlur(src.mean(1)[:,None,:],(1,125),sigmaX=21,sigmaY=21)
    base=(1-b)*B(R,2.)+b*prior
    V,H=grad(U,1.),grad(R,2.)
    nv,nh=[np.linalg.norm(x,axis=-1) for x in (V,H)]
    cos=(V*H).sum(2)/np.maximum(nv*nh,1.e-6)
    keep=(cos>cut)&(nh>.028)&(nv>.17)&(F>.35)
    w=amplitude*cv2.dilate(keep.astype('f'),np.ones((3,3),'uint8'))
    base+=.5*(F*A*need)[...,None]*(U-B(U,2.))
    value=base+w[...,None]*np.clip(U-B(U,radius),-.18,.18)
    return value.clip(0,1),w
def apply_sparse(test,r,groups,save):
    with patch.multiple(pl,calc=vote,digest2=digest_sparse):pl.runplus(test,r,groups,save)
if __name__=='__main__':
    if sys.argv[1]=='dev':
        for r in rows(False):apply_sparse(False,r,sparse,False)
    else:
        from key20_score import score
        score(False,list(sparse),'sparse_dev')
        report(False,rows(False),sparse,'sparse_dev',lambda r:base/r['scene']/'GT.png')

