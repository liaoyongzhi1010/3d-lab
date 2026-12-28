"""Separate broad illumination drift from persistent detail on a single endpoint."""
from key20_size import *
digest2=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('key20_size.py').read_bytes()).hexdigest()
# Additional brightness movement, detail level, gating, smoothing.
variants={'Smooth':(0,0,'joint',4),'Edge':(.10,.55,'joint',4),'Light':(.18,.40,'joint',6),
          'Neutral':(0,.40,'joint',6),'Patch':(.08,.30,'temporal',6),'Focus':(.05,.75,'scale',4),
          'Frame':(.10,.55,'joint',2),'Room':(.08,.35,'source',5)}
def calc(R,U,F,A,need,m,src,cfg):
    beta,eta,tag,s=cfg
    blur=lambda v:cv2.GaussianBlur(v,(0,0),float(s))
    if tag=='copy':return R,np.zeros_like(F)
    if tag=='raw':return U,np.ones_like(F)
    conf=F*A
    if tag=='scale':conf*=need
    if tag=='temporal':conf=F
    if tag=='nostable':conf=A*float(F[m].mean())
    if tag=='noagree':conf=F*float(A[m].mean())
    if tag=='flat':conf=np.full_like(F,float(np.mean(conf[m])))
    if tag=='nofreq':
        return R+eta*conf[...,None]*(U-R),eta*conf
    base=blur(R)
    guide=blur(U)
    broad=base+beta*(guide-base)
    if tag=='source':
        prior=cv2.GaussianBlur(src.mean(1)[:,None,:],(1,125),sigmaX=21,sigmaY=21)
        broad=base+beta*(prior-base)
    if tag=='nosmooth':broad+=R-base
    w=eta*conf
    color=broad+w[...,None]*(U-guide)
    return color.clip(0,1),w
@torch.no_grad()
def runplus(test,r,groups,save=False):
    k,b,d,a,gen,held=f.paths(r['n'],test)
    folder=base/k
    src,tra,_=inputs(folder,k)
    loc=out/k
    tick=f.start('patch',5500)
    K,T,m,F,A,need,R,U,pc=maps(folder,loc,src,tra)
    photo=f.rgb(loc/'wide.png')
    shared=time.monotonic()-tick
    for name,cfg in groups.items():
        t=time.monotonic()
        col,w=calc(R,U,F,A,need,m,photo,cfg)
        pack=K,T,m,col,col,np.zeros_like(col)
        model=make({j:v.clone() for j,v in pc.items()},loc,a,pack,(1.,1.,0,True,'W'))
        if save:
            saveviews(model,folder,r,a,held,name,gen)
            torch.save({key:x.cpu() for key,x in model.items()},folder/(name+'.pt'))
            np.savez_compressed(folder/(name+'_confidence.npz'),weight=w,mask=m,flow=F,agreement=A,need=need)
        else:f.save(f.render(model,np.array(r['K']),np.array(r['T'])),folder/(name+'.png'))
        f.report(t,folder/(name+'.json'),scene=k,group=name,sha=digest2,cfg=cfg,shared_seconds=shared,
                 added=len(model['xyz'])-491520,weight=float(w[m].mean()))
if __name__=='__main__':
    if sys.argv[1]=='dev':
        for r in rows(False):runplus(False,r,variants)
    else:
        from key20_score import score
        score(False,list(variants),'polish_dev')

