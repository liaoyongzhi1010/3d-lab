"""Test whether occlusion-constrained new Gaussians preserve the source.
Only where added support contributes do we ask for the calibrated endpoint."""
from stretch3_guard import *
@torch.no_grad()
def reveal(pc,d,src,K,T):
    N=len(pc['xyz'])
    pc=add(pc,d,src,K,T,'Safe')
    m=np.load(d/'24.npz')
    U=m['U'].astype('f')/255
    W=m['W'].astype('f')/255
    visible=alpha(pc,K[24],T[24],N).clip(0,1)
    a=visible*blur(m['stable'].astype('f')/255,2)
    return pc,f.tensor(W+a[...,None]*(U-W))
def fit(r,g):
    d,src,old,K,T,other=setup(r)
    meta=json.loads((d/'ready.json').read_text())
    assert meta['source']==digest(src/'wide.pt')
    assert g=='Reveal'
    st=d/(g+'.json')
    if st.exists():return
    tick=f.start(g,6500)
    src0=f.image(src/'wide.png')
    data={}
    for i in range(1,25):
        rgb,w=guide(d,i,True)
        data[i]=f.tensor(rgb)
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(8)])
    seq=np.r_[seq,np.full(48,24)]
    pc,xyz,opt=parameters(load(src))
    with (d/(g+'_trace.csv')).open('w') as log:
        print('step,frame,source,aux',file=log)
        for step,i in enumerate(seq,1):
            if step==193:
                model=f.decode(pc)
                model,data[24]=reveal(model,d,src,K,T)
                pc,xyz,opt=parameters(model)
            opt.zero_grad(set_to_none=True)
            model=f.decode(pc)
            main=f.residual(wide(model,K[0],T[0]),src0).mean()
            pred=f.render(model,K[i],T[i])
            aux=f.residual(pred,data[i]).mean()
            loss=main+.5*aux
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            with torch.no_grad():pc['xyz'].lerp_(xyz,.07)
            print(step,i,main.item(),aux.item(),sep=',',file=log)
    with torch.no_grad():
        model=f.decode(pc)
        assert all(torch.isfinite(v).all() for v in model.values())
        store(model,K,T,d,g)
        torch.save({name:x.cpu() for name,x in model.items()},d/(g+'.pt'))
        reload=torch.load(d/(g+'.pt'),weights_only=True,map_location='cuda')
        for j in [0,24,25]:
            err=(f.render(reload,K[j],T[j]).clamp(0,1)-f.image(d/f'{g}_{j}.png')).abs().max().item()
            assert err<=1.01/255,err
            np.save(d/f'{g}_alpha_{j}.npy',alpha(model,K[j],T[j],meta['n_gaussians']))
    f.report(tick,st,scene=r['scene'],sha=digest(Path(__file__)),group=g,seed=123,steps=len(seq),added=len(xyz)-meta['n_gaussians'],weights=digest(d/(g+'.pt')),lr=f.settings['lr'])
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:fit(r,g)

