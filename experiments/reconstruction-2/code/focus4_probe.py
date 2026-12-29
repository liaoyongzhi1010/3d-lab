"""Diagnostics without photo references: neighbouring projective drift, foreground depth, coverage."""
from stretch3_guard import *
from detail20_lift import sc
import csv
def box(r):
    x,y=regions[r['n']]
    return np.s_[y:y+110,x:x+160]
def moments(pc,K,T):
    fov=tuple(sc.focal2fov(K[i,i],n) for i,n in enumerate([512,320]))
    P=sc.getProjectionMatrix(.01,100.,*fov,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
    V=gpu(T).T
    C=-V[3,:3]@V[:3,:3].T
    z=pc['xyz']@V[:3,2]+V[3,2]
    col=torch.stack([z,z*z,torch.ones_like(z)],dim=-1)
    a,b,u=sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,fov,(320,512),V.new_zeros((3,)),1,override_color=col)['render'].cpu().numpy()
    mu=a/np.maximum(u,.01)
    return mu,np.sqrt(np.maximum(0,b/np.maximum(u,.01)-mu**2))
def measure(r,K,T,d):
    def gray(i):return cv2.cvtColor(np.load(d/f'{i}.npz')['U'],cv2.COLOR_RGB2GRAY)
    a=gray(24)
    y,x=np.mgrid[:320,:512]
    zz=np.load(d/'depth.npy')
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(K[24]).T
    pts=(rays*zz[...,None]-T[24][:3,3])@T[24][:3,:3]
    for i in (23,21,18):
        b=gray(i)
        flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,4,15,4,5,1.2,0)
        q=(pts@T[i][:3,:3].T+T[i][:3,3])@K[i].T
        uv=q[...,:2]/q[...,2:].clip(.01)-.5
        e=np.linalg.norm(uv-np.stack([x,y],-1)-flow,axis=2)
        mask=(edge(np.stack([a]*3,-1).astype('f')/255)>.015)&(uv.min(2)>=0)&(uv[...,0]<512)&(uv[...,1]<320)
        v=e[box(r)][mask[box(r)]]
        print(r['n'],i,'edge pixels, drift p50/p90',len(v),np.percentile(v,[50,90]))
@torch.no_grad()
def probe(r):
    d,src,old,K,T,_=setup(r)
    tick=f.start('front',5300)
    pc=load(src)
    measure(r,K,T,d)
    mu,sd=moments(pc,K[24],T[24])
    np.savez(d/'front4.npz',mu=mu,sd=sd)
    print('depth cv',np.percentile((sd/mu.clip(.01))[box(r)],[25,50,90]))
    for name,scale in [('Lower',.88),('Wider',1.14),('Soft',1.35)]:
        g='F4'+name
        store(dict(pc,scaling=pc['scaling']*scale),K,T,d,g)
        f.report(tick,d/(g+'.json'),scene=r['scene'],sha=digest(Path(__file__)),scale=scale,steps=0)
if __name__=='__main__':
    for r in cases():probe(r)

