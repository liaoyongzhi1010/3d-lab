"""Shrink only the out-of-frustum DC component toward the source row-color prior."""
from width_model import out,rep,idx,f,camera,getlock
from prepare import root
from pathlib import Path
import torch,numpy as np,json,cv2,sys,hashlib
sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
dev={'M25':('Mix',.25),'M50':('Mix',.5),'E25':('Equal',.25),'E50':('Equal',.5)}
def config():
    q=json.loads((rep/'tone_lock.json').read_text())
    assert q['sha']==sha
    return q
def variants(test):
    if not test:return dev
    q=config()
    a=q['beta']
    return {g:('W' if g=='Plain' else g,a) for g in ['Plain','NoVideo','Equal','Mix','OneCrop']}
def fix(pc,K,rgb,beta):
    q=pc['xyz']@torch.tensor(K,dtype=torch.float32,device='cuda').T
    x,y=(q[:,:2]/q[:,2:].clamp_min(.01)).T
    # 2 px guard band, then 12 px ramp, defined in the original camera only.
    w=beta*((torch.maximum(-28-x,x-540)-2)/12).clamp(0,1)
    w=torch.where(q[:,2]>.01,w,0.)
    row=rgb.mean(1)
    row=cv2.GaussianBlur(row[:,None,:],(1,125),sigmaX=21,sigmaY=21)[:,0]
    prior=torch.tensor(row,dtype=torch.float32,device='cuda')[y.long().clamp(0,319)]
    pc['features_dc'][:,0].lerp_((prior-.5)/.28209479177,w[:,None])
    return int((w>0).sum())
@torch.no_grad()
def render(test):
    assert getlock()['primary']=='Mix'
    for n in idx(test):
        k,b,d,a,gen,held=f.paths(n,test)
        loc=out/k
        K,T=a['K'],a['T']
        for tag,(g,beta) in variants(test).items():
            dest=loc/'tone'/tag
            dest.mkdir(exist_ok=True,parents=True)
            t=f.start('tone',5100)
            p=loc/'wide.pt' if g=='W' else loc/g/'final.pt'
            pc=torch.load(p,map_location='cuda',weights_only=True)
            count=fix(pc,K[0],f.rgb(loc/'wide.png'),beta)
            for i in [0]+held+[gen[-1]]:f.save(f.render(pc,K[i],T[i]),dest/f'{i:02}.png')
            for i,ki,ti in camera(k,test):f.save(f.render(pc,ki,ti),dest/f'{i:02}.png')
            if test:
                for r in json.loads((rep/'unseen18.json').read_text())['cameras']:
                    if r['scene']==k and r['frame']>=0:f.save(f.render(pc,np.array(r['K']),np.array(r['T'])),dest/'extra.png')
            torch.save({j:v.cpu() for j,v in pc.items()},dest/'final.pt')
            f.report(t,dest/'stats.json',scene=k,group=tag,checkpoint=g,sha=sha,beta=beta,corrected=count)
if __name__=='__main__':render(sys.argv[1]=='test')
