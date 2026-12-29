"""Paired TTO from a fixed set of videos, with optional topology changes."""
from signal6_maps import *
from focus4_multi import seed_surface,parameters
from key20_fit import gpu
import scene as sc

def render(model,K,T):
    fov=tuple(sc.focal2fov(K[i,i],w) for i,w in enumerate([512,320]))
    P=sc.getProjectionMatrix(.01,100.,*fov,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
    V=gpu(T).T
    return sc.render_predicted(sc.render_cfg,model,V,V@P,P,-V[3,:3]@V[:3,:3].T,fov,(320,512),V.new_full((3,),.5),1)

def support(m,mode):
    if mode not in ('Keep','Rim','RimFlat'):return weight(m,mode)
    seen,edge,source,temp=m.astype('f')
    if mode=='Keep':return np.where(edge>.5,1.,np.where(seen>.5,source,temp))
    # No RGB blend. Base weight one; allow extra support near depth breaks.
    return 1.+2.*edge*(temp if mode=='Rim' else 1.)
@torch.no_grad()
def details(d,pc,K,T):
    from focus4_pcd import extension,back,insert,smooth
    W,V,new,z,old,_,hidden,conf=extension(d,K,T)
    front=np.maximum(.70*z,np.minimum(z,.93*old))
    m=np.load(dest/d.name/'m24.npy').astype('f')
    # Reuse depth-aligned seed construction, restricting additions to stable fine structures.
    area=cv2.dilate((new|hidden(front)|(m[1]>.5)).astype('uint8'),np.ones((13,13),'uint8'))
    hp=np.abs(V-smooth(V,2)).mean(2)
    use=(area>0)&(smooth(hp,1.5)>.018)&(conf>.45)&(front>.1)
    aligned=np.clip(V-.78*smooth(V-W,14),0,1)
    y,x=np.where(use)
    orig=len(pc['xyz'])
    p=back(front,K,T)
    pc=insert(pc,(gpu(p[y,x]),gpu(front[y,x]),gpu(x).long(),gpu(y).long()),aligned,K)
    pc['opacity'][orig:,0]=gpu(.13*conf[y,x])
    return pc
def fit(r,name):
    d,src,_,K,T,_=setup(r)
    out=dest/d.name
    log=out/(name+'.json')
    if log.exists():return
    mode,*options=name.split('_')
    assert mode in ['Equal','Edge','Photo','Flow','Both','Keep','Rim','RimFlat'] and set(options)<=set(['Seed','Grow','Long','Detail'])
    tick=f.start('fit',6000)
    meta=json.loads((out/'maps.json').read_text())
    s,pose,key,_=keypose(d)
    assert digest(src/'wide.pt')==meta['source'] and digest(s/'poses.npz')==meta['cameras']
    cam=np.load(s/'poses.npz')
    ck,ct=cam['K'],cam['T']
    src0=f.image(src/'wide.png')
    model=load(src)
    orig=len(model['xyz'])
    if 'Seed' in options:model=seed_surface(d,model,key,pose,'Seed')
    if 'Detail' in options:model=details(d,model,key,pose)
    pc,xyz,opt=parameters(model)
    initial=len(xyz)
    grow='Grow' in options
    events=[]
    if grow:
        import signal6_density as adp
        stats=adp.Stats(pc)
    targets={}
    for i in range(1,25):
        path=s/'video'/f'{i:02}.png'
        assert digest(path)==meta['video'][str(i)]
        w=support(np.load(out/f'm{i}.npy'),mode)
        targets[i]=f.image(path),gpu(w) if w.sum()>0 else None
    rng=np.random.default_rng(123)
    order=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(15 if 'Long' in options else 5)])
    records=[]
    for step,i in enumerate(order,1):
        opt.zero_grad(set_to_none=True)
        model=f.decode(pc)
        main=f.residual(wide(model,ck[0],ct[0]),src0).mean()
        view=render(model,ck[i],ct[i])
        v,w=targets[i]
        pix=f.residual(view['render'],v)
        aux=pix.mean() if mode=='Equal' else (pix*w).sum()/w.sum() if w is not None else pix.sum()*0
        loss=main+.5*aux
        assert torch.isfinite(loss)
        loss.backward()
        if grow:stats.add(view)
        opt.step()
        with torch.no_grad():pc['xyz'].lerp_(xyz,.07)
        if grow and step in [48,96]:
            xyz,event=stats.update(pc,xyz,opt,step)
            events.append(event)
        records.append([step,i,main.item(),aux.item(),len(xyz)])
    np.savetxt(out/(name+'_trace.csv'),records,delimiter=',',header='step,frame,source,video,count',comments='')
    with torch.no_grad():
        model=f.decode(pc)
        assert all(torch.isfinite(x).all() for x in model.values())
        path=out/(name+'.pt')
        torch.save({k:v.cpu() for k,v in model.items()},path)
        saved=torch.load(path,map_location='cuda',weights_only=True)
        store(saved,K,T,out,name)
    f.report(tick,log,n=r['n'],scene=d.name,group=name,seed=123,steps=len(order),initial=initial,original=orig,
             final=len(xyz),events=events,weights=digest(path),sha=digest(Path(__file__)),
             density=digest(Path(adp.__file__)) if grow else '')
if __name__=='__main__':
    for g in sys.argv[1:]:
        for row in cases():fit(row,g)
