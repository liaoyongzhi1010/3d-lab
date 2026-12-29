"""Diagnostic intervention on existing old splats. Neither selection nor fitting uses held-out photos."""
from stretch3_prepare import *
from focus4_pcd import keypose
def quaternion_to_matrix(q):
    w,x,y,z=torch.nn.functional.normalize(q,dim=-1).unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).view(-1,3,3)
from key20_fit import gpu
import scene as sc
folder=base.parent/'axis5'
folder.mkdir(exist_ok=True)
def ellipse(pc,K,T):
    rot=gpu(T[:3,:3])
    pos=pc['xyz']@rot.T+gpu(T[:3,3])
    axes=(rot@quaternion_to_matrix(pc['rotation']))*pc['scaling'][:,None,:]
    focal=gpu([K[0,0],K[1,1]])
    z=pos[:,2].clip(min=.01)
    xy=pos[:,:2]/z[:,None]
    uv=xy*focal+gpu(K[:2,2])
    J=(axes[:,:2]-xy[...,None]*axes[:,2:3])*focal[None,:,None]/z[:,None,None]
    a,b=J.unbind(1)
    h=a.square().sum(1)+.3
    v=b.square().sum(1)+.3
    d=torch.sqrt((h-v).square()+4*(a*b).sum(1).square())
    major=torch.sqrt(.5*(h+v+d))
    minor=torch.sqrt((.5*(h+v-d)).clamp_min(.3))
    valid=(pos[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<512)&(uv[:,1]>=0)&(uv[:,1]<320)
    return major,major/minor,valid
def candidates(pc,cam):
    a,_,_=ellipse(pc,cam['K'][0],cam['T'][0])
    votes=torch.zeros_like(a)
    for i in (12,16,20,24):
        b,ratio,valid=ellipse(pc,cam['K'][i],cam['T'][i])
        votes+=valid&(b>=2.)&(ratio>=2.5)&(b>=1.4*a)
    return votes>=2
def contrib(pc,K,T,selected,n):
    fov=tuple(sc.focal2fov(K[i,i],size) for i,size in enumerate([512,320]))
    P=sc.getProjectionMatrix(.01,100.,*fov,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
    V=gpu(T).T
    C=-V[3,:3]@V[:3,:3].T
    col=torch.zeros_like(pc['xyz'])
    col[:n,0]=selected.float()
    col[n:,1]=1.
    col[:,2]=1.
    return sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,fov,(320,512),V.new_zeros((3,)),1,override_color=col)['render'][:2].cpu().numpy()
@torch.no_grad()
def run(r):
    d,src,_,K,T,other=setup(r)
    out=folder/d.name
    out.mkdir(exist_ok=True)
    tick=f.start('axis',5000)
    meta=json.loads((d/'ready.json').read_text())
    pc=load(src)
    cam=np.load(keypose(d)[0]/'poses.npz')
    ix=candidates(pc,cam)
    n=len(ix)
    assert n==meta['n_gaussians'] and digest(src/'wide.pt')==meta['source']
    np.save(out/'candidates.npy',ix.cpu().numpy())
    raw=f.rgb(src/'wide.png')
    z=np.load(src/'wide_depth.npy')
    z[:,28:-28]=np.load(paths(r['n'],False)[1]/'depth_layers.npy')[0]
    for j in [24,25]:
        _,seen,edge=project(raw,z,K[0],K[j],T[j])
        assert np.array_equal(~seen&~edge,np.load(d/f'{j}.npz')['reg']==2)
        np.save(out/f'seen_{j}.npy',seen)
    for tag in ['F4Core','F4Complete']:
        pc=torch.load(d/(tag+'.pt'),map_location='cuda',weights_only=True)
        assert digest(d/(tag+'.pt'))==json.loads((d/(tag+'.json')).read_text())['weights']
        idx=torch.where(ix)[0]
        axis=pc['scaling'][idx].argmax(1)
        for j in [0,24,25]:
            assert abs(f.render(pc,K[j],T[j]).clip(0,1)-f.image(d/f'{tag}_{j}.png')).max()<1.01/255
            np.save(out/f'{tag}_contrib{j}.npy',contrib(pc,K[j],T[j],ix,n))
        shrunk=dict(pc,scaling=pc['scaling'].clone())
        shrunk['scaling'][idx,axis]*=.65
        store(shrunk,K,T,out,tag+'Shrink')
        if tag=='F4Complete':
            for j in [0,24,25]:
                np.save(out/f'{tag}_after{j}.npy',contrib(shrunk,K[j],T[j],ix,n))
    f.report(tick,out/'check.json',scene=d.name,n=r['n'],selected=int(ix.sum()),initial=n,added=len(pc['xyz'])-n,sha=digest(Path(__file__)))
if __name__=='__main__':
    for r in cases():run(r)
