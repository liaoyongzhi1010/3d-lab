"""Anchor detail to one synthetic observation; penalise the real source at all updates."""
from detail20_lift import *
from optimize import residual,settings,decode
from detail20_ref import digest
def density(K,T,K0,Z):
    y,x=np.mgrid[:320,:568]
    pt=np.stack([x-27.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(K0).T*Z[...,None]
    q=(pt@T[:3,:3].T+T[:3,3])@K.T
    u,v=(q[...,:2]/q[...,2:].clip(.1)).transpose(2,0,1)
    valid=(q[...,2]>.1)&(u>=0)&(u<512)&(v>=0)&(v<320)
    z=np.zeros((320,512),np.float32)
    np.add.at(z,(v[valid].astype(int),u[valid].astype(int)),1.)
    return smooth(z,2)
def attenuate(pc,K,T,K0,z0,weight):
    xyz=pc['xyz']
    uv=xyz@gpu(K0).T
    x,y=(uv[:,:2]/uv[:,2:].clamp_min(.01)).unbind(-1)
    off=(x< -29)|(x>541)|(y< -1)|(y>321)
    occ=xyz[:,2]>gpu(z0)[y.long().clamp(0,319),(x+28).long().clamp(0,567)]*1.06
    q=(xyz@gpu(T[:3,:3]).T+gpu(T[:3,3]))@gpu(K).T
    u,v=(q[:,:2]/q[:,2:].clamp_min(.01)).unbind(-1)
    a=gpu(weight)[v.long().clamp(0,319),u.long().clamp(0,511)]
    suppress=((off|occ)&(q[:,2]>.1))*a
    return dict(pc,opacity=pc['opacity']*(1-.97*suppress[:,None]))
@torch.enable_grad()
def fit(pc,tra,loc,src,target,mask,regular=False):
    K,T=tra['K'],tra['T']
    p={k:v.clone().detach() for k,v in pc.items()}
    xyz=p['xyz'].clone()
    p['opacity']=torch.logit(p['opacity'],eps=1e-6)
    p['scaling']=p['scaling'].clamp_min(1e-8).log()
    opt=torch.optim.Adam([dict(params=[v.requires_grad_(True)],lr=settings['lr'][k]) for k,v in p.items()],eps=1e-8)
    src0=f.image(loc/'wide.png')
    weight=gpu(mask)
    target=gpu(target).permute(2,0,1)
    traces=[]
    for step,j in enumerate(np.random.default_rng(123).permutation(np.arange(1,25)),1):
        opt.zero_grad(set_to_none=True)
        model=decode(p)
        main=residual(wide(model,K[0],T[0]),src0).mean()
        if regular:aux=residual(f.render(model,K[j],T[j]),f.image(src/f'video/{j:02}.png')).mean()
        else:
            pred=f.render(model,K[24],T[24])
            aux=(residual(pred,target)*weight).sum()/weight.sum().clamp_min(1)
        loss=main+.5*aux
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        with torch.no_grad():p['xyz'].lerp_(xyz,.07)
        traces.append([step,main.item(),aux.item()])
    with torch.no_grad():return decode(p),traces
@torch.no_grad()
def generate(r,dev,variants,tag):
    folder,loc,b=files(r,dev)
    k=r['scene']
    src,tra,meta=inputs(folder,k)
    t=f.start('anchor',6900)
    K,T,K0=tra['K'][24],tra['T'][24],tra['K'][0]
    z0=source_depth(loc)
    pc=torch.load(folder/'Uniform.pt',map_location='cuda',weights_only=True)
    data=np.load(b/'guide.npz')
    m,seen,stable,z,need=[data[x] for x in ('missed','seen','stable','depth','need')]
    V=f.rgb(src/'video/24.png')
    A=img(load(loc),K,T)
    R=img(pc,K,T)
    U=np.clip(V-np.median((V-A)[seen],0).clip(-.15,.15),0,1)
    rho=density(K,T,K0,z0)
    # Find a contiguous region of weak first-view support, even if z-mesh labels some pixels visible.
    weak=(rho<.6)&(cv2.dilate(m.astype('uint8'),np.ones((81,81),'uint8'))>0)
    union=cv2.morphologyEx(np.uint8(m|weak),cv2.MORPH_CLOSE,np.ones((17,17),'uint8')).astype(bool)
    weight=smooth(union.astype('f'),2)
    guard=attenuate(pc,K,T,K0,z0,weight)
    coords=place(union,K,T,K0,z0,z,False)
    S=smooth(R,3)
    # Separate spatial scales to prevent global colour shifts.
    local=U-smooth(U,5)
    low=smooth(U,5)-smooth(R,5)
    tone=(S+.7*local+low.clip(-.05,.05)).clip(0,1)
    confidence=smooth(np.abs(U-A).mean(2),6)
    conf=1/(1+(confidence/.15)**2)
    mild=S+.55*(conf*stable)[...,None]*local
    anchor=S+(.45*stable)[...,None]*(local+low.clip(-.08,.08))
    colors={'Rich':tone,'Clean':U,'Mild':mild,'SoftGate':anchor,'Equal144':R,'Joint':tone,'Simple':tone,'Deblur':tone,'NoInsert':tone,'NoUpdate':tone}
    masks={}
    for name in variants:
        st=time.monotonic()
        target=colors[name].clip(0,1)
        model=pc if name in ['Equal144','Simple','NoInsert','Joint'] else guard
        if name not in ['NoInsert','Equal144']:model=insert(model,coords,target,K)
        if name in ['Equal144','Joint','NoInsert','Deblur']:
            model,trace=fit(model,tra,loc,src,target,weight,name=='Equal144')
            np.savetxt(b/(name+'_trace.csv'),trace,delimiter=',',header='step,source,aux')
        with torch.no_grad():
            f.save(f.render(model,np.array(r['K']),np.array(r['T'])),b/(name+'.png'))
            f.save(f.render(model,K0,tra['T'][0]),b/(name+'_0.png'))
            if not dev:torch.save({g:v.cpu() for g,v in model.items()},b/(name+'.pt'))
            c=alpha(model,K,T,len(pc['xyz']))
            masks[name]=dict(added=len(model['xyz'])-len(pc['xyz']),mean=float(c[m].mean()),coverage=float((c[m]>.5).mean()),visible=float(c[seen].mean()),seconds=time.monotonic()-st)
            if name=='Rich':Image.fromarray((255*c.clip(0,1)).astype('uint8')).save(b/'guard_alpha.png')
    np.savez_compressed(b/'density.npz',rho=rho,union=union)
    f.report(t,b/(tag+'.json'),scene=k,counts=masks,source=meta['sha256_inputs'],sha=digest(Path(__file__)))
pilot=['Simple','Rich','Clean','Mild','SoftGate','NoInsert','Deblur','Equal144','Joint']
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        for r in devrows():
            if not (files(r,True)[2]/'anchor.json').exists():generate(r,True,pilot,'anchor')
    if sys.argv[1]=='score':
        from detail20_score import evaluate
        evaluate('anchor',True,['W','Uniform']+pilot,['Uniform','Clean','Rich','Deblur'])

