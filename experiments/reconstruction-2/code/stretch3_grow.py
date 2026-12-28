"""Test-time densification controlled by the original geometry and video only."""
from stretch3_fit import *
from detail20_lift import insert,place,source_depth,gpu,alpha

@torch.no_grad()
def add(pc,d,src,K,T,g):
    m=np.load(d/'24.npz')
    col=m['U'].astype('f')/255
    depth=np.load(d/'depth.npy')
    w=cv2.GaussianBlur((m['reg']!=0).astype('f'),(0,0),2)
    ok=(m['reg']!=0)&(w>.35)&(depth>.1)
    if g=='Safe':
        coords=place(ok,K[24],T[24],K[0],source_depth(src),depth,False)
    else:
        y,x=np.where(ok)
        rays=gpu(np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K[24]).T)
        rot=T[24][:3,:3]
        z=gpu(depth[ok])*.95
        coords=(rays*z[:,None]-gpu(T[24][:3,3]))@gpu(rot),z,gpu(x).long(),gpu(y).long()
    return insert(pc,coords,col,K[24])
def parameters(pc):
    pc={k:v.detach().clone() for k,v in pc.items()}
    xyz=pc['xyz'].clone()
    pc['opacity']=torch.logit(pc['opacity'],eps=1.e-6)
    pc['scaling']=pc['scaling'].clamp_min(1.e-8).log()
    opt=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=f.settings['lr'][name]) for name,x in pc.items()],eps=1.e-8)
    return pc,xyz,opt
def grow(r,groups):
    d,src,old,K,T,other=setup(r)
    meta=json.loads((d/'ready.json').read_text())
    assert meta['source']==digest(src/'wide.pt')
    for g in groups:
        assert g in ['Safe','Tail','Grow']
        st=d/(g+'.json')
        if st.exists():continue
        tick=f.start(g,6500)
        src0=f.image(src/'wide.png')
        data={}
        for i in range(1,25):
            rgb,w=targets(d,i,'Balance')
            data[i]=f.tensor(rgb),torch.as_tensor(w,device='cuda')
        rng=np.random.default_rng(123)
        seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(8)])
        seq=np.r_[seq,np.full(48,24)]
        pc,xyz,opt=parameters(load(src))
        with (d/(g+'_trace.csv')).open('w') as log:
            print('step,frame,source,aux',file=log)
            for step,i in enumerate(seq,1):
                if step==193:
                    model=f.decode(pc)
                    if g!='Tail':model=add(model,d,src,K,T,g)
                    pc,xyz,opt=parameters(model)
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
                if g!='Tail':
                    np.save(d/f'{g}_alpha_{j}.npy',alpha(model,K[j],T[j],meta['n_gaussians']))
        f.report(tick,st,scene=r['scene'],sha=digest(Path(__file__)),group=g,seed=123,steps=len(seq),added=len(xyz)-meta['n_gaussians'],weights=digest(d/(g+'.pt')),lr=f.settings['lr'])
if __name__=='__main__':
    for r in cases():grow(r,sys.argv[1:])

