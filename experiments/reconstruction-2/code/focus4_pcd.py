"""Add missing surfaces inferred from a generated point-conditioned view at its own camera."""
from focus4_add import without
from focus4_fit import *
def keypose(d):
    s=prev/d.name/'sweep'
    cam=np.load(s/'poses.npz')
    pose=cam['T'][24]
    K=cam['K'][24]
    assert json.loads((s/'video/complete.json').read_text())['seed']==123
    return s,pose,K,cam['K'][0]
def back(z,K,T):
    y,x=np.mgrid[:320,:512]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(K).T
    return (rays*z[...,None]-T[:3,3])@T[:3,:3]
def extension(d,K,T):
    s,_,_,K0=keypose(d)
    masks=np.load(s/'24.npz')
    new=masks['unseen']
    z=np.load(d/'pcd_z.npy')
    old=np.load(d/'pcd_front.npy')
    W=f.rgb(d/'pcd_W.png')
    V=f.rgb(s/'video/24.png')
    visible=masks['visible']
    offset=np.median((V-W)[visible],axis=0).clip(-.25,.25)
    V=(V-offset).clip(0,1)
    stable=temporal(V[:,:,::-1],(f.rgb(s/'video/23.png')-offset).clip(0,1)[:,:,::-1])
    def hidden(depth):
        pt=back(depth,K,T)
        p=pt@K0.T
        u,v=(p[...,:2]/p[...,2:].clip(.01)).transpose(2,0,1)
        outside=(u< -29)|(u>=541)|(v< -1)|(v>=321)
        Z=source_depth(prev/'init'/d.name)
        occ=pt[...,2]>1.07*Z[v.astype(int).clip(0,319),(u+28).astype(int).clip(0,567)]
        return outside|occ
    conf=smooth(stable.astype('f'),4)
    seen=hidden(z)
    return W,V,new,z,old,seen,hidden,conf
@torch.no_grad()
def build(d,pc,K,T,g):
    W,V,new,z,old,unobs,hidden,conf=extension(d,K,T)
    # Only a short depth trim to stop stretched splats occluding the new surface.
    front=np.maximum(.72*z,np.minimum(z,.93*old))
    u=hidden(front)
    use=(u|new)&(conf>.30)
    m=smooth(use.astype('f'),2)
    if g=='Lift':front=z
    if g=='Broad':
        use=(cv2.dilate(use.astype('uint8'),np.ones((25,25),'uint8'))>0)&(conf>.30)
        m=smooth(use.astype('f'),3)
    if g!='NoAdd':
        y,x=np.where(use)
        points=back(front,K,T)
        coords=gpu(points[y,x]),gpu(front[y,x]),gpu(x).long(),gpu(y).long()
        pc=insert(pc,coords,V,K)
    return pc,W+m[...,None]*(V-W),m
def fit(r,g,init=build,steps=120,version=__file__,rate=.18):
    d,src,old,K,T,_=setup(r)
    name='F4'+g
    info=d/(name+'.json')
    if info.exists():return
    tic=f.start(name,5000)
    meta=json.loads((d/'ready.json').read_text())
    assert digest(src/'wide.pt')==meta['source']
    src0=f.image(src/'wide.png')
    s,pose,key,_=keypose(d)
    model,t,w=init(d,load(src),key,pose,g)
    Image.fromarray(pack(w)).save(d/(name+'_mask.png'))
    Image.fromarray(pack(t)).save(d/(name+'_target.png'))
    f.save(f.render(model,key,pose),d/(name+'_before.png'))
    auxref=f.tensor(t)
    pc,xyz,opt=parameters(model)
    for pg in opt.param_groups:pg['lr']*=rate
    trace=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        model=f.decode(pc)
        a=wide(model,K[0],T[0])
        b=f.render(model,key,pose)
        main=f.residual(a,src0).mean()
        aux=f.residual(b,auxref).mean()
        loss=main+.5*aux
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        with torch.no_grad():pc['xyz'].lerp_(xyz,.07)
        trace.append([step+1,main.item(),aux.item()])
    np.savetxt(d/(name+'_trace.csv'),trace,delimiter=',',header='step,source,key',comments='')
    with torch.no_grad():
        model=f.decode(pc)
        assert all(torch.isfinite(v).all() for v in model.values())
        torch.save({k:v.cpu() for k,v in model.items()},d/(name+'.pt'))
        again=torch.load(d/(name+'.pt'),weights_only=True,map_location='cuda')
        store(again,K,T,d,name)
        for j in [0,24,25]:
            err=(f.render(model,K[j],T[j]).clamp(0,1)-f.image(d/f'{name}_{j}.png')).abs().max().item()
            assert err<=1.01/255,err
            if len(xyz)>meta['n_gaussians']:np.save(d/f'{name}_alpha_{j}.npy',alpha(again,K[j],T[j],meta['n_gaussians']))
    f.report(tic,info,scene=r['scene'],group=name,steps=steps,rate=rate,seed=123,sha=digest(Path(version)),added=len(xyz)-meta['n_gaussians'],weights=digest(d/(name+'.pt')))

if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:
            fit(r,g)
            without(r,g)

