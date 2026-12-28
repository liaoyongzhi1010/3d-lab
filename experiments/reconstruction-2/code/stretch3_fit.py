"""Scene-only refinement. No target photographs read here."""
from stretch3_prepare import *
def targets(d,i,g):
    m=np.load(d/f'{i}.npz')
    reg=m['reg']
    raw=g in ('Uniform','Zone')
    rgb=m['V' if raw else 'U'].astype('f')/255
    weights=np.array([.05,1.,.25] if g not in ['Uniform','CalEqual'] else [1.,1.,1.],dtype='f')
    w=weights[reg]
    return rgb,w
def run(r,g):
    d,src,old,K,T,other=setup(r)
    meta=json.loads((d/'ready.json').read_text())
    assert meta['source']==digest(src/'wide.pt')
    st=d/(g+'.json')
    if st.exists():return
    tick=f.start(g,6000)
    pc=load(src)
    src0=f.image(src/'wide.png')
    data={}
    for i in range(1,25):
        rgb,w=targets(d,i,g)
        data[i]=f.tensor(rgb),torch.as_tensor(w,device='cuda')
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(10)])
    xyz=pc['xyz'].detach().clone()
    pc['opacity']=torch.logit(pc['opacity'],eps=1.e-6)
    pc['scaling']=pc['scaling'].clamp_min(1.e-8).log()
    opt=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=f.settings['lr'][name]) for name,x in pc.items()],eps=1.e-8)
    with (d/(g+'_trace.csv')).open('w') as log:
        print('step,frame,source,aux',file=log)
        for step,i in enumerate(seq,1):
            opt.zero_grad(set_to_none=True)
            model=f.decode(pc)
            main=f.residual(wide(model,K[0],T[0]),src0).mean()
            target,w=data[i]
            pred=f.render(model,K[i],T[i])
            aux=(f.residual(pred,target)*w).sum()/w.sum().clamp_min(1)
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
    f.report(tick,st,scene=r['scene'],sha=digest(Path(__file__)),group=g,seed=123,steps=len(seq),added=len(xyz)-meta['n_gaussians'],weights=digest(d/(g+'.pt')),lr=f.settings['lr'])
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:run(r,g)

