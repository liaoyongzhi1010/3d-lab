"""Same 24 synthetic cameras and schedule as the equal control; initialise missing surfaces once."""
from focus4_join import *
def seed_surface(d,pc,K,T,g):
    W,V,new,z,old,unobs,hidden,conf=extension(d,K,T)
    front=np.maximum(.70*z,np.minimum(z,.93*old))
    missing=new|hidden(front)
    gate=smooth(missing.astype('f'),5)*np.clip((conf-.24)/.30,0,1)
    aligned=np.clip(V-.78*smooth(V-W,14),0,1)
    if g!='Track':
        orig=len(pc['xyz'])
        y,x=np.where(gate>.10)
        xyz=back(front,K,T)
        pc=insert(pc,(gpu(xyz[y,x]),gpu(front[y,x]),gpu(x).long(),gpu(y).long()),aligned,K)
        a=.48 if g=='Build' else .13
        pc['opacity'][orig:,0]=gpu(a*gate[y,x])
    return pc
def fit(r,g,init=seed_surface,steps=120,version=__file__,rate=1.):
    d,src,old,K,T,_=setup(r)
    name='F4'+g
    info=d/(name+'.json')
    if info.exists():return
    tic=f.start(name,5000)
    meta=json.loads((d/'ready.json').read_text())
    assert digest(src/'wide.pt')==meta['source']
    src0=f.image(src/'wide.png')
    s,pose,key,_=keypose(d)
    cam=np.load(s/'poses.npz')
    model=init(d,load(src),key,pose,g)
    pc,xyz,opt=parameters(model)
    data={i:f.image(s/'video'/f'{i:02}.png') for i in range(1,25)}
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(5)])
    for k,pg in zip(pc,opt.param_groups):
        if g!='Mixed' and k not in ['features_dc','features_rest']:pg['lr']*=.18
    trace=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        model=f.decode(pc)
        a=wide(model,K[0],T[0])
        j=seq[step]
        b=f.render(model,cam['K'][j],cam['T'][j])
        auxref=data[j]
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

