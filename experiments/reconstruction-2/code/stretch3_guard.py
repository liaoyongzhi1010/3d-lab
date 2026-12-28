"""Only transfer stable local detail where existing geometry has low support."""
from stretch3_grow import *
def blur(a,s):
    return cv2.GaussianBlur(a,(0,0),s)
def edge(a):
    f=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    return blur(cv2.magnitude(cv2.Sobel(f,-1,1,0),cv2.Sobel(f,-1,0,1))/8,4)
def guide(d,i,control=False):
    m=np.load(d/f'{i}.npz')
    W=m['W'].astype('f')/255
    U=m['U'].astype('f')/255
    a,b=edge(W),edge(U)
    stable=blur(m['stable'].astype('f')/255,3)
    weak=blur((m['reg']!=0).astype('f'),3)
    # Neighbour agreement is a proxy for repeatability, not for truth.
    gain=np.clip((b-a)/(.004+.5*a),0,1)
    w=blur(weak*gain*np.clip((stable-.25)/.40,0,1),2)
    if control:w*=0
    V=np.clip(U-.70*blur(U-W,12),0,1)
    return W+w[...,None]*(V-W),w
@torch.no_grad()
def improve(pc,d,K,T,rgb,w):
    depth=np.load(d/'depth.npy')
    ok=(w>.32)&(depth>.1)
    y,x=np.where(ok)
    rays=gpu(np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T)
    z=gpu(depth[ok])*.95
    coords=(rays*z[:,None]-gpu(T[:3,3]))@gpu(T[:3,:3]),z,gpu(x).long(),gpu(y).long()
    return insert(pc,coords,rgb,K)
def fit(r,g):
    d,src,old,K,T,other=setup(r)
    meta=json.loads((d/'ready.json').read_text())
    assert meta['source']==digest(src/'wide.pt')
    assert g in ['Guard','Patch','Self']
    st=d/(g+'.json')
    if st.exists():return
    tick=f.start(g,6500)
    src0=f.image(src/'wide.png')
    data={}
    for i in range(1,25):
        rgb,w=guide(d,i,g=='Self')
        data[i]=f.tensor(rgb)
    Image.fromarray(pack(w)).save(d/(g+'_weight.png'))
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(8)])
    seq=np.r_[seq,np.full(48,24)]
    pc,xyz,opt=parameters(load(src))
    with (d/(g+'_trace.csv')).open('w') as log:
        print('step,frame,source,aux',file=log)
        for step,i in enumerate(seq,1):
            if step==193:
                model=f.decode(pc)
                if g=='Patch':model=improve(model,d,K[24],T[24],rgb,w)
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
            if g=='Patch':np.save(d/f'{g}_alpha_{j}.npy',alpha(model,K[j],T[j],meta['n_gaussians']))
    f.report(tick,st,scene=r['scene'],sha=digest(Path(__file__)),group=g,seed=123,steps=len(seq),added=len(xyz)-meta['n_gaussians'],weights=digest(d/(g+'.pt')),lr=f.settings['lr'])
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:fit(r,g)

