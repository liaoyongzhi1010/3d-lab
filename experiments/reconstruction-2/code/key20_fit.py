"""Endpoint colour transfer to real 3D Gaussians. Only uses the source and the 15-deg video."""
from key20_data import *
from structure_front import old_depth
sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# video low band, detail, influence on exterior, add key, checkpoint
grid={'Raw':(1,1,0,True,'Mix'),'Mid':(.5,.6,.5,True,'Mix'),'Low':(.25,.35,.6,True,'Mix'),
      'Weak':(.15,.18,.7,True,'Mix'),'Flat':(0,0,.7,True,'Mix'),'Tint':(.35,.4,.7,False,'Mix'),
      'Warp':(.35,.5,.8,False,'Equal'),'Bright':(.35,.5,.8,True,'Equal')}
def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def getdata(loc,b,a,gen):
    i=gen[-1]
    K,T=a['K'][i],a['T'][i]
    src=f.rgb(loc/'wide.png')
    m=np.load(loc/'masks'/f'{i:02}.npz')
    v=f.rgb(f.pcdir(b)/'video'/f'{i:02}.png')
    w=f.rgb(loc/'W'/f'{i:02}.png')
    bias=np.median((v-w)[m['visible']],axis=0).clip(-.15,.15)
    video=(v-bias).clip(0,1)
    row=cv2.GaussianBlur(src.mean(1)[:,None,:],(1,125),sigmaX=21,sigmaY=21)
    low=cv2.GaussianBlur(video,(0,0),6.)
    return K,T,m['unseen'],row,low,video-low
def make(pc,loc,a,data,cfg):
    beta,detail,amount,key,g=cfg
    K,T,mask,row,low,hi=data
    color=(row+beta*(low-row)+detail*hi).clip(0,1)
    xyz=pc['xyz']
    def project(xyz,K):
        q=xyz@gpu(K).T
        uv=q[:,:2]/q[:,2:].clamp_min(.01)
        return uv[:,0],uv[:,1],q[:,2]
    u,v,z=project(xyz,a['K'][0])
    weight=amount*((torch.maximum(-28-u,u-540)-2)/10).clamp(0,1)*(z>.01)
    x,y,d=project(xyz@gpu(T[:3,:3]).T+gpu(T[:3,3]),K)
    yy=y.long().clamp(0,319)
    xx=x.long().clamp(0,511)
    ok=(x>=0)&(x<512)&(y>=0)&(y<320)&(d>.1)&gpu(mask)[yy,xx].bool()
    prior=gpu(row[:,0])[v.long().clamp(0,319)]
    c=torch.where(ok[:,None],gpu(color)[yy,xx],prior)
    pc['features_dc'][:,0].lerp_((c-.5)/.28209479177,weight[:,None])
    if not key:return pc
    dz=old_depth(pc,K,T)
    plane=np.median(dz[mask&(dz>.08)])*.72
    yi,xi=np.where(mask)
    rays=np.stack([xi+.5,yi+.5,np.ones(len(yi))],1)@np.linalg.inv(K).T
    pt=gpu((rays*plane-T[:3,3])@T[:3,:3])
    u,v,z=project(pt,a['K'][0])
    off=(u< -30)|(u>542)|(v< -2)|(v>322)
    occ=z>1.05*gpu(np.load(loc/'wide_depth.npy'))[v.long().clamp(0,319),(u+28).long().clamp(0,567)]
    keep=(off|occ)&(z>.08)
    pt=pt[keep]
    N=len(pt)
    r=.58*plane/np.sqrt(K[0,0]*K[1,1])
    ex=dict(xyz=pt,opacity=pt.new_full((N,1),.9),scaling=pt.new_full((N,3),float(r)),
       rotation=gpu([[1.,0,0,0]]).repeat(N,1),features_dc=((gpu(color[yi,xi])[keep]-.5)/.28209479177)[:,None,:],
       features_rest=pt.new_zeros((N,3,3)))
    return {k:torch.cat([v,ex[k]]) for k,v in pc.items()}
@torch.no_grad()
def render(test,groups,save=False):
    f.start('load',6600)
    for r in rows(test):
        k,b,d,a,gen,held=f.paths(r['n'],test)
        assert k==r['scene'] and r['frame']>gen[-1]
        loc=out/k
        folder=base/k
        f.check(b,a,gen,held)
        data=getdata(loc,b,a,gen)
        for name,cfg in groups.items():
            t=time.monotonic()
            pc=torch.load(path(loc,cfg[-1]),map_location='cuda',weights_only=True)
            model=make(pc,loc,a,data,cfg)
            assert all(v.isfinite().all() for v in model.values())
            f.save(f.render(model,np.array(r['K']),np.array(r['T'])),folder/(name+'.png'))
            if save:
                for j in [0,gen[-1]]+held:f.save(f.render(model,a['K'][j],a['T'][j]),folder/(name+f'_{j}.png'))
                torch.save({j:v.cpu() for j,v in model.items()},folder/(name+'.pt'))
            f.report(t,folder/(name+'.json'),scene=k,sha=sha,group=name,added=len(model['xyz'])-491520,cfg=cfg)
if __name__=='__main__':render(False,grid)

