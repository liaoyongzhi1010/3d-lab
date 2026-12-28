"""One endpoint of the same sweep anchors new Gaussian colors. No target pose or photo in make_model()."""
from key20_sweep import f,base,out,rows,inputs,saveviews,load,make
from key20_frame import closure
from gate import temporal
import torch,cv2,numpy as np,json,sys,time,hashlib
from pathlib import Path
sha=hashlib.sha256(Path(__file__).read_bytes()+(Path(__file__).parent/'key20_frame.py').read_bytes()).hexdigest()
# Fit source plus 24 region targets, then add only in uncovered areas.
# beta is the maximum fraction of video deviation from the already optimized scene.
modes={'Cap':(.4,'both',True),'Soft':(.22,'both',True),'Flow':(.4,'flow',True),'Hard':(.70,'both',True),
       'Mean':(.22,'fixed',True),'Base':(0,'fixed',True),'Loose':(1.,'flow',True),
       'NoFrame':(.4,'both',False),'Geo':(.40,'agree',True)}
def fitdata(folder,loc,src,tra):
    K,T=tra['K'][24],tra['T'][24]
    W=f.render(load(loc),K,T).permute(1,2,0).clamp(0,1).cpu().numpy()
    V=f.rgb(src/'video/24.png')
    U=f.rgb(folder/'Zone_target.png')
    m=np.load(src/'24.npz')['unseen']
    F=temporal(V[:,:,::-1],f.rgb(src/'video/23.png')[:,:,::-1])
    F=cv2.GaussianBlur(F,(0,0),2)
    A=1/(1+(cv2.GaussianBlur(np.abs(U-W).mean(2),(0,0),6)/.15)**2)
    rec,detect=closure(np.rint(W*255)/255,m)
    prev=torch.load(folder/'Zone.pt',weights_only=True,map_location='cuda')
    R=f.render(prev,K,T).permute(1,2,0).clamp(0,1).cpu().numpy()
    return K,T,m,U,F,A,rec,detect,R,prev
def make_model(values,loc,a,cfg):
    K,T,m,U,F,A,rec,detect,R,pc=values
    beta,score,use=cfg
    weight=beta*dict(both=F*A,flow=F,agree=A,fixed=np.ones_like(F))[score]
    color=(R+weight[...,None]*(U-R)).clip(0,1)
    if use and detect:color=rec
    parts=K,T,m,color,color,np.zeros_like(color)
    model=make({j:v.clone() for j,v in pc.items()},loc,a,parts,(1.,1.,0.,True,'W'))
    return model,weight,detect if use else False
@torch.no_grad()
def run(r,test,groups,save=False):
    k,b,d,a,gen,held=f.paths(r['n'],test)
    folder=base/k
    src,tra,_=inputs(folder,k)
    loc=out/k
    tick=f.start('insert',5700)
    values=fitdata(folder,loc,src,tra)
    shared=time.monotonic()-tick
    for name,cfg in groups.items():
        t=time.monotonic()
        model,w,detect=make_model(values,loc,a,cfg)
        assert all(v.isfinite().all() for v in model.values())
        if save:
            saveviews(model,folder,r,a,held,name,gen)
            torch.save({key:x.cpu() for key,x in model.items()},folder/(name+'.pt'))
            np.savez_compressed(folder/(name+'_confidence.npz'),weight=w,mask=values[2],flow=values[4],agreement=values[5])
        else:f.save(f.render(model,np.array(r['K']),np.array(r['T'])),folder/(name+'.png'))
        f.report(t,folder/(name+'.json'),scene=k,group=name,sha=sha,cfg=cfg,shared_seconds=shared,
                 added=len(model['xyz'])-491520,frame_rule=detect,weight=float(w[values[2]].mean()))
if __name__=='__main__':
    if sys.argv[1]=='render':
        for r in rows(False):run(r,False,modes)
    else:
        from key20_score import score
        score(False,list(modes),'guard_dev')

