"""Exploratory ray feasibility study. Use synthetic endpoint and 3DGS, no evaluation RGB."""
from key20_color import *
import key20_final as fx,key20_ref as cf,key20_album as album,key20_score as sc
from key20_size import gpu,maps
from structure_front import old_depth
from region500_metrics import dump,read,cuts
from key20_summary import stats
names=['RayLocal','RaySharp','RayFull']
sig=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def proposed(K,T,a,loc,mask,depth):
    y,x=np.where(mask)
    rays=gpu(np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T)
    C=gpu(-T[:3,:3].T@T[:3,3])
    direction=rays@gpu(T[:3,:3])
    K0=gpu(a['K'][0])
    z0=gpu(np.load(loc/'wide_depth.npy'))
    z=gpu(depth[mask]).clamp_min(.20)
    ref=z.median()
    # Search from a coherent plane toward the camera, preferring the farthest feasible point.
    dz=torch.minimum(z*.83,ref*1.2).clamp_min(.15)
    ds=dz[None]*torch.linspace(1.,.12,24,device='cuda')[:,None]
    pts=C+ds[...,None]*direction[None]
    q=pts@K0.T
    uv=q[...,:2]/q[...,2:].clamp_min(.01)
    u,v=uv.unbind(-1)
    off=(u< -30)|(u>542)|(v< -2)|(v>322)
    occ=pts[...,2]>1.03*z0[v.long().clamp(0,319),(u+28).long().clamp(0,567)]
    good=(q[...,2]>.1)&(off|occ)&(ds>.1)
    ok=good.any(0)
    d=(ds*good).amax(0)[ok]
    xyz=C+direction[ok]*d[:,None]
    return xyz,d,gpu(x).long()[ok],gpu(y).long()[ok]
def insert(pc,coords,col,K):
    pt,d,x,y=coords
    radius=.55*d/np.sqrt(K[0,0]*K[1,1])
    n=len(x)
    add=dict(xyz=pt,opacity=pt.new_full((n,1),.90),scaling=radius[:,None].repeat(1,3),
       rotation=gpu([[1.,0,0,0]]).repeat(n,1),features_dc=((gpu(col)[y,x]-.5)/.28209479177)[:,None,:],
       features_rest=pt.new_zeros((n,3,3)))
    return {j:torch.cat([v,add[j]]) for j,v in pc.items()}
@torch.no_grad()
def runray(split):
    for r in fx.track(split):
        k=r['scene'];loc=out/k;folder=base/k
        _,b,d,a,gen,held=(cf.paths if split=='structure' else f.paths)(r['n'],split=='review')
        tick=f.start('ray',6500)
        src,tra,_=inputs(folder,k)
        K,T,m,F,A,need,_,U,_=maps(folder,loc,src,tra)
        pc=torch.load(folder/'Uniform.pt',weights_only=True,map_location='cuda')
        R=f.render(pc,K,T).permute(1,2,0).cpu().numpy().clip(0,1)
        frame=f.rgb(src/'video/24.png')
        W=f.render(load(loc),K,T).permute(1,2,0).cpu().numpy().clip(0,1)
        vis=np.load(src/'24.npz')['visible']
        V=(frame-np.median((frame-W)[vis],axis=0).clip(-.15,.15)).clip(0,1)
        depth=old_depth(pc,K,T)
        mask=cv2.dilate(m.astype('uint8'),np.ones((31,31),'uint8')).astype(bool)
        mask=m|(mask&(need>.4))
        coords=proposed(K,T,a,loc,mask,depth)
        B=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
        L=B(R,2)
        A0=1/(1+(B(np.abs(V-W).mean(2),5)/.15)**2)
        colors=[L+.75*(F*A0*need)[...,None]*(V-B(V,2)),.45*R+.55*V+.45*(V-B(V,3)),V]
        for g,col in zip(names,colors):
            model=insert(pc,coords,col.clip(0,1),K)
            saveviews(model,folder,r,a,held,g,gen)
            if split=='structure':
                e=next(q for q in cf.secondary() if q['scene']==k)
                f.save(f.render(model,np.array(e['K']),np.array(e['T'])),folder/'second'/(g+'.png'))
            torch.save({j:v.cpu() for j,v in model.items()},folder/(g+'.pt'))
        f.report(tick,folder/'ray.json',scene=k,sha=sig,added=len(coords[0]),attempted=int(mask.sum()),unseen=int(m.sum()))
def examine(split):
    with patch.object(f,'paths',cf.paths if split=='structure' else f.paths),patch.object(sc,'rows',lambda _:fx.track(split)):
        sc.score(split=='review',names,'ray_'+split)
        if split=='structure':
            class Subpath:
                def __truediv__(self,rel):return base/rel/'second' if len(rel)==16 else base/rel
            with patch.object(sc,'rows',lambda _:cf.secondary()),patch.object(sc,'base',Subpath()):sc.score(False,names,'ray_extra')
    edges=[]
    for r in fx.track(split):
        k=r['scene'];folder=base/k
        gt=read(fx.root/'results/single15/review'/k/'GT.png' if split=='review' else folder/'GT.png')
        m=np.load(folder/'mask.npz')['unseen']
        for g in names:
            edges.append(dict(scene=k,group=g,**stats(gt,read(folder/(g+'.png')),m),**{j:json.loads((folder/'ray.json').read_text())[j] for j in ['attempted','added','unseen']}))
    dump(base/('ray_'+split+'_edges.csv'),edges)
    album.primary='--'
    for part in ['fresh','extra'] if split=='structure' else ['dev' if split=='dev' else 'test']:
        for g in ['EqualLocal','RayFull','RaySharp']:album.build(part,g)
if __name__=='__main__':
    for split in ('structure','dev','review'):
        (runray if sys.argv[1]=='run' else examine)(split)

