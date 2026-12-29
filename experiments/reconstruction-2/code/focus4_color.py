"""Hold shape near its initial value and fit appearance of the scene to one sharp endpoint."""
from focus4_ray import *
def proposal(d,g):
    W,U,w=field(d)
    q=np.load(d/'24.npz')
    # Smooth only finely repeating artefacts not supported in the video.
    diff=np.abs(W-smooth(W,.72)).mean(2)
    src=np.abs(U-smooth(U,.72)).mean(2)
    ripple=np.clip((smooth(diff,3)-smooth(src,3))/.005,0,1)
    base=W+(smooth(W,1.05)-W)*ripple[...,None]
    V=np.clip(U-.8*smooth(U-W,11),0,1)
    if g=='Base':w*=0
    if g=='Light':w*=.40
    return base+w[...,None]*(V-base),w
def build(d,pc,K,T,g):
    t,w=proposal(d,g)
    return pc,t,w
def fit(r,g,init=build,steps=64,version=__file__,rate=.55):
    d,src,old,K,T,_=setup(r)
    name='F4'+g
    info=d/(name+'.json')
    if info.exists():return
    tic=f.start(name,5000)
    meta=json.loads((d/'ready.json').read_text())
    assert digest(src/'wide.pt')==meta['source']
    src0=f.image(src/'wide.png')
    model,t,w=init(d,load(src),K[24],T[24],g)
    Image.fromarray(pack(w)).save(d/(name+'_mask.png'))
    Image.fromarray(pack(t)).save(d/(name+'_target.png'))
    f.save(f.render(model,K[24],T[24]),d/(name+'_before.png'))
    auxref=f.tensor(t)
    pc,xyz,opt=parameters(model)
    for key,pg in zip(pc,opt.param_groups):
        pg['lr']*=rate if 'features' in key else .014
    trace=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        model=f.decode(pc)
        a=wide(model,K[0],T[0])
        b=f.render(model,K[24],T[24])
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
        for g in sys.argv[1:]:fit(r,g)

