"""Full scene test time fits using a single cached sweep, no reference images."""
from key20_data import *
from width_fit import wide
from key20_fit import make
sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
groups=['Uniform','Zone','Blend','Key']
def inputs(folder,k):
    src=folder/'sweep'
    tra=np.load(src/'poses.npz')
    meta=json.loads((src/'video/complete.json').read_text())
    assert meta['seed']==123 and meta['scene']==k and meta['options']['ddim_steps']==50
    items=[src/'source.png']+[src/'A'/f'{i:02}.png' for i in range(1,25)]
    assert meta['sha256_inputs']==hashlib.sha256(b''.join(p.read_bytes() for p in items)).hexdigest()
    cam=np.load(src/'video/cameras.npz')
    assert all(np.array_equal(tra[t],cam[t]) for t in ('K','T','timestamps'))
    return src,tra,meta
def load(loc):
    return torch.load(loc/'wide.pt',weights_only=True,map_location='cuda')
@torch.no_grad()
def targets(loc,src,tra):
    pc=load(loc)
    data={}
    for i in range(1,25):
        m=np.load(src/f'{i:02}.npz')
        V=f.rgb(src/'video'/f'{i:02}.png')
        W=f.render(pc,tra['K'][i],tra['T'][i]).permute(1,2,0).cpu().numpy().clip(0,1)
        bias=np.median((V-W)[m['visible']],axis=0).clip(-.15,.15)
        U=(V-bias).clip(0,1)
        mask=m['unseen'][...,None]
        Z=np.where(mask,U,W)
        data[i]=[f.tensor(v) for v in (V,Z,(W+Z)/2)]
    return data
def saveviews(model,folder,r,a,held,name,gen):
    f.save(f.render(model,np.array(r['K']),np.array(r['T'])),folder/(name+'.png'))
    for j in [0,gen[-1]]+held:f.save(f.render(model,a['K'][j],a['T'][j]),folder/(name+f'_{j}.png'))
def run(test,r,which):
    k,b,d,a,gen,held=f.paths(r['n'],test)
    assert k==r['scene'] and r['frame']>gen[-1]
    folder=base/k
    loc=out/k
    src,tra,meta=inputs(folder,k)
    K,T=tra['K'],tra['T']
    assert np.min(np.linalg.norm(T-np.array(r['T']),axis=(1,2)))>1.e-4
    tick=f.start('setup',7000)
    src0=f.image(loc/'wide.png')
    assert torch.equal(src0[:,:,28:-28],f.image(src/'source.png'))
    data=targets(loc,src,tra)
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(5)]).tolist()
    shared=time.monotonic()-tick
    for g in which:
        st=folder/(g+'.json')
        if st.exists():
            assert json.loads(st.read_text())['sha']==sha
            continue
        t=f.start('fit',6300)
        pc=load(loc)
        ix={'Uniform':0,'Zone':1,'Blend':2,'Key':1}[g]
        if g=='Key':
            color=data[24][ix].permute(1,2,0).cpu().numpy()
            pack=K[24],T[24],np.load(src/'24.npz')['unseen'],color,color,np.zeros_like(color)
            pc=make(pc,loc,a,pack,(1.,1.,0,True,'W'))
        xyz=pc['xyz'].detach().clone()
        pc['opacity']=torch.logit(pc['opacity'],eps=1.e-6)
        pc['scaling']=pc['scaling'].clamp_min(1.e-8).log()
        opt=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=f.settings['lr'][name]) for name,x in pc.items()],eps=1.e-8)
        with (folder/(g+'_trace.csv')).open('w') as log:
            print('step,frame,source,aux',file=log)
            for step,i in enumerate(seq,1):
                opt.zero_grad(set_to_none=True)
                model=f.decode(pc)
                main=f.residual(wide(model,K[0],T[0]),src0).mean()
                aux=f.residual(f.render(model,K[i],T[i]),data[i][ix]).mean()
                loss=main+.5*aux
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                with torch.no_grad():pc['xyz'].lerp_(xyz,.07)
                print(step,i,main.item(),aux.item(),sep=',',file=log)
        with torch.no_grad():
            model=f.decode(pc)
            assert all(torch.isfinite(v).all() for v in model.values())
            saveviews(model,folder,r,a,held,g,gen)
            f.save(data[24][ix],folder/(g+'_target.png'))
            torch.save({name:x.cpu() for name,x in model.items()},folder/(g+'.pt'))
        f.report(t,st,scene=k,sha=sha,group=g,seed=123,steps=len(seq),added=len(xyz)-491520,shared_seconds=shared,inputs=meta['sha256_inputs'])
if __name__=='__main__':
    test=sys.argv[1]=='test'
    run(test,next(r for r in rows(test) if r['scene']==sys.argv[2]),groups)

