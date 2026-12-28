"""Single endpoint correction using input row colour and a gated band of video detail."""
import key20_polish as pl
from key20_polish import *
from unittest.mock import patch
vdev={'Color':(.16,.75,'joint',4),'ColorT':(.16,.30,'flow',4),'ColorS':(.16,.75,'scale',4),
      'LowS':(.16,.45,'scale',4),'Short':(.16,.75,'scale',2),'Long':(.16,.75,'scale',8),
      'Clear':(.10,.95,'scale',4),'Sharp':(.16,1.25,'scale',4)}
hashcode=hashlib.sha256(Path(__file__).read_bytes()+pl.digest2.encode()).hexdigest()
def comp(R,U,F,A,need,m,src,cfg):
    beta,eta,tag,s=cfg
    blur=lambda v:cv2.GaussianBlur(v,(0,0),float(s))
    prior=cv2.GaussianBlur(src.mean(1)[:,None,:],(1,125),sigmaX=21,sigmaY=21)
    if tag=='copy':return R,np.zeros_like(F)
    if tag=='raw':return U,np.ones_like(F)
    base=blur(R)
    broad=base+beta*(prior-base)
    conf=F*A
    if tag=='flow':conf=F
    if tag=='scale':conf*=need
    if tag=='static':conf=np.full_like(F,float(np.mean((F*A*need)[m])))
    if tag=='none':conf=np.zeros_like(F)
    if tag=='noflow':conf=F[m].mean()*A*need
    if tag=='noagree':conf=F*A[m].mean()*need
    if tag=='noscale':conf=F*A*need[m].mean()
    if tag=='nocont':conf=F*A*need
    w=eta*conf
    return (broad+w[...,None]*(U-blur(U))).clip(0,1),w
def run(test,r,groups,save):
    with patch.multiple(pl,calc=comp,digest2=hashcode):pl.runplus(test,r,groups,save)
if __name__=='__main__':
    if sys.argv[1]=='dev':
        for r in rows(False):run(False,r,vdev,False)
    else:
        from key20_score import score
        score(False,list(vdev),'color_dev')

