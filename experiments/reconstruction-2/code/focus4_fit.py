"""Single sharp keyframe detail transfer. No holdout RGB or preset crop in optimisation."""
from focus4_probe import *
def smooth(a,s=1.):
    return cv2.GaussianBlur(a,(0,0),s)
def target(d,g):
    m=np.load(d/'24.npz')
    W=m['W'].astype('f')/255
    U=m['U'].astype('f')/255
    # Preserve the original colour field, transfer video detail.
    V=np.clip(U-.78*smooth(U-W,13),0,1)
    conf=smooth(m['stable'].astype('f')/255,3)
    gain=(edge(U)+.002)/(edge(W)+.002)
    risk=smooth((m['reg']!=0).astype('f'),6)
    mask=smooth(np.clip(risk*2,0,1)*np.clip((conf-.30)/.38,0,1)*np.clip((gain-.85)/.55,0,1),3)
    if g=='Quiet':mask*=0
    prior=smooth(W,.83)
    t=prior+mask[...,None]*(V-prior)
    return t,mask
@torch.no_grad()
def points(pc,d,K,T,rgb,w):
    pack=np.load(d/'front4.npz')
    mu,sd=pack['mu'],pack['sd']
    z=cv2.medianBlur(np.maximum(.75*mu,.965*mu-sd),3)
    y,x=np.where((w>.25)&(z>.1))
    rays=gpu(np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T)
    dist=gpu(z[y,x])
    xyz=(rays*dist[:,None]-gpu(T[:3,3]))@gpu(T[:3,:3])
    return insert(pc,(xyz,dist,gpu(x).long(),gpu(y).long()),rgb,K)
def recipe(d,pc,K,T,g):
    t,w=target(d,g)
    if g in ['Solid']:pc=points(pc,d,K,T,t,w)
    return pc,t,w
def fit(r,g,init=recipe,steps=96,version=__file__,rate=.35):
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
    for pg in opt.param_groups:pg['lr']*=rate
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

