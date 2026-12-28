"""Rerendering visible splat size and refining regions where an extended view lacks reliable coverage."""
import scene as sc
from key20_guard import *
import hashlib
from key20_fit import gpu
import key20_fit as keys
digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# candidate design on the development fold only
family={'Coarse':(.20,'all'),'Small':(.16,'stable'),'Vivid':(.55,'stable'),'Spread':(.38,'spread'),
        'Repair':(.50,'repair'),'Bound':(.35,'bounded'),'Surface':(.25,'repair'),'Midway':(.38,'stable')}
def sigma(pc,K,T):
    fov=(sc.focal2fov(K[0,0],512),sc.focal2fov(K[1,1],320))
    P=sc.getProjectionMatrix(.01,100.,*fov,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
    V=gpu(T).T
    C=-V[3,:3]@V[:3,:3].T
    z=pc['xyz']@V[:3,2]+V[3,2]
    size=(np.sqrt(K[0,0]*K[1,1])*pc['scaling'].amax(1)/z.clamp_min(.01)).clamp_max(40)
    colors=torch.stack([size,torch.ones_like(size),torch.zeros_like(size)],dim=-1)
    radii,alpha,_=sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,fov,(320,512),V.new_zeros((3,)),1,override_color=colors)['render'].cpu().numpy()
    return radii/np.maximum(alpha,.01),alpha
def maps(folder,loc,src,tra):
    K,T=tra['K'][24],tra['T'][24]
    W=load(loc)
    size,alpha=sigma(W,K,T)
    mask=np.load(src/'24.npz')
    m=mask['unseen']
    t=np.quantile(size[mask['visible']],.90)
    need=np.maximum(1-alpha,np.clip((size-t)/max(t,.05),0,1))
    V=f.rgb(src/'video/24.png')
    U=f.rgb(folder/'Zone_target.png')
    F=np.load(folder/'reliability/24.npy')
    pc=torch.load(folder/'Blend.pt',map_location='cuda',weights_only=True)
    R=f.render(pc,K,T).permute(1,2,0).clamp(0,1).cpu().numpy()
    S=f.render(W,K,T).permute(1,2,0).clamp(0,1).cpu().numpy()
    A=1/(1+(cv2.GaussianBlur(np.abs(U-S).mean(2),(0,0),5)/.15)**2)
    np.savez_compressed(folder/'size.npz',max_sigma=size,transmittance=1-alpha,threshold=t,need=need,flow=F,agreement=A)
    return K,T,m,F,A,need,R,U,pc
@torch.no_grad()
def runsize(test,r,groups,save=False):
    k,b,d,a,gen,held=f.paths(r['n'],test)
    folder=base/k
    src,tra,_=inputs(folder,k)
    loc=out/k
    tick=f.start('size',5700)
    K,T,m,F,A,need,R,U,pc=maps(folder,loc,src,tra)
    shared=time.monotonic()-tick
    for name,(beta,g) in groups.items():
        tick=time.monotonic()
        mask=m.copy()
        if g=='all':q=np.ones_like(F)
        if g=='stable':q=F*A
        if g=='spread':q=F*need
        if g=='repair':q=F*A*need
        if g=='bounded':q=F*np.sqrt(A)
        if g=='static':q=np.full_like(F,(F*A*need)[m].mean())
        if g=='noflow':q=F[m].mean()*A*need
        if g=='noagree':q=F*A[m].mean()*need
        if g=='noscale':q=F*A*need[m].mean()
        if g=='blank':q=np.zeros_like(F)
        if g in ('repair','spread','static','noflow','noagree'):
            mask=m&(need>.1)
        color=(R+beta*q[...,None]*(U-R)).clip(0,1)
        if mask.sum()>0:
            pack=K,T,mask,color,color,np.zeros_like(color)
            model=make({j:v.clone() for j,v in pc.items()},loc,a,pack,(1.,1.,0,True,'W'))
        else:model=pc
        if save:
            saveviews(model,folder,r,a,held,name,gen)
            torch.save({key:x.cpu() for key,x in model.items()},folder/(name+'.pt'))
            np.savez_compressed(folder/(name+'_confidence.npz'),weight=beta*q,mask=mask,flow=F,agreement=A,need=need)
        else:f.save(f.render(model,np.array(r['K']),np.array(r['T'])),folder/(name+'.png'))
        f.report(tick,folder/(name+'.json'),scene=k,group=name,sha=digest,cfg=[beta,g],shared_seconds=shared,
                 added=len(model['xyz'])-491520,weight=float((beta*q)[m].mean()))
if __name__=='__main__':
    if sys.argv[1]=='dev':
        for r in rows(False):runsize(False,r,family)
    else:
        from key20_score import score
        score(False,list(family),'size_dev')

