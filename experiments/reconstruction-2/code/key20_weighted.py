"""Paired soft screening of video supervision, frozen per-pixel weights and masks."""
from key20_sweep import *
from gate import temporal
from key20_frame import closure
from key20_fit import gpu
sha2=hashlib.sha256(Path(__file__).read_bytes()+(Path(__file__).parent/'key20_frame.py').read_bytes()).hexdigest()
devmodes=['Score','Rank','Calm','Lines']
def flows(folder):
    src=folder/'sweep'
    dest=folder/'reliability'
    dest.mkdir(exist_ok=True)
    if (dest/'timer.json').exists():return
    tick=time.monotonic()
    imgs={i:f.rgb(src/'video'/f'{i:02}.png')[:,:,::-1] for i in range(1,25)}
    for i,img in imgs.items():
        conf=np.mean([temporal(img,imgs[j]) for j in (i-1,i+1) if j in imgs],axis=0)
        np.save(dest/f'{i:02}.npy',cv2.GaussianBlur(conf,(0,0),2).astype('f'))
    (dest/'timer.json').write_text(json.dumps(dict(seconds=time.monotonic()-tick)))
@torch.no_grad()
def data(loc,folder,src,tra):
    pc=load(loc)
    values={}
    for i in range(1,25):
        masks=np.load(src/f'{i:02}.npz')
        V=f.rgb(src/'video'/f'{i:02}.png')
        W=f.render(pc,tra['K'][i],tra['T'][i]).permute(1,2,0).cpu().numpy().clip(0,1)
        bias=np.median((V-W)[masks['visible']],axis=0).clip(-.15,.15)
        U=(V-bias).clip(0,1)
        flow=np.load(folder/'reliability'/f'{i:02}.npy')
        m=masks['unseen']
        agree=1/(1+(cv2.GaussianBlur(np.abs(U-W).mean(2),(0,0),5)/.15)**2)
        values[i]=W,U,flow,agree,m
    return values
def target(g,values):
    W,U,F,A,m=values
    s=F*A
    def rank(q):
        if not m.any():return np.zeros_like(q)
        p=np.median(q[m])
        return cv2.GaussianBlur((q>p).astype('f'),(0,0),2)
    if g=='Score':w=s
    elif g=='Rank':w=rank(s)
    elif g=='NoAgreement':w=rank(F)
    elif g=='NoFlow':w=rank(A)
    elif g=='Light':w=.20+.60*s
    elif g in ['Calm','Lines','Static','FlatFlow','FlatAgree']:
        if g=='FlatFlow':s=A*F[m].mean() if m.any() else s
        if g=='FlatAgree':s=F*A[m].mean() if m.any() else s
        w=np.broadcast_to(.40,F.shape) if g=='Static' else (.1+.8*s)
    elif g=='EqualMean':w=np.full_like(F,s[m].mean() if m.any() else 0)
    else:raise KeyError(g)
    delta=(U-W)*w[...,None]
    if g in ['Calm','Lines','Static','FlatFlow','FlatAgree']:
        # Transfer the broad colour correction and keep uncertain finer features attenuated.
        L=cv2.GaussianBlur(U-W,(0,0),4)
        delta=.45*L+w[...,None]*(U-W-L)
    return (W+m[...,None]*delta).clip(0,1),w*m
def runw(test,r,groups):
    k,b,d,a,gen,held=f.paths(r['n'],test)
    assert k==r['scene'] and r['frame']>gen[-1]
    folder=base/k
    loc=out/k
    src,tra,meta=inputs(folder,k)
    K,T=tra['K'],tra['T']
    tick=f.start('setup',7000)
    src0=f.image(loc/'wide.png')
    values=data(loc,folder,src,tra)
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(np.arange(1,25)) for _ in range(5)]).tolist()
    shared=time.monotonic()-tick
    for g in groups:
        st=folder/(g+'.json')
        if st.exists():
            assert json.loads(st.read_text())['sha']==sha2
            continue
        t=f.start('fit',6300)
        pc=load(loc)
        maps={i:target(g,v) for i,v in values.items()}
        detect=False
        if g=='Lines':
            w,u,_,_,m=values[24]
            col,detect=closure(np.rint(w*255)/255,m)
            if detect:
                pack=K[24],T[24],m,col,col,np.zeros_like(col)
                pc=make(pc,loc,a,pack,(1.,1.,0,True,'W'))
                for i in range(19,25):
                    w,u,_,_,mi=values[i]
                    overlay,good=closure(np.rint(w*255)/255,mi)
                    if good:maps[i]=(overlay,maps[i][1])
        ys={i:f.tensor(v[0]) for i,v in maps.items()}
        np.savez_compressed(folder/(g+'_maps.npz'),values=np.stack([maps[i][1] for i in range(1,25)]).astype('f'))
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
                aux=f.residual(f.render(model,K[i],T[i]),ys[i]).mean()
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
            f.save(ys[24],folder/(g+'_target.png'))
            torch.save({name:x.cpu() for name,x in model.items()},folder/(g+'.pt'))
        f.report(t,st,scene=k,sha=sha2,group=g,seed=123,steps=len(seq),added=len(xyz)-491520,shared_seconds=shared,inputs=meta['sha256_inputs'],line=detect)
if __name__=='__main__':
    if sys.argv[1]=='flow':
        from key20_fresh import sel
        pending=rows(False)+rows(True)+sel()
        while pending:
            for r in pending.copy():
                folder=base/r['scene']
                if (folder/'sweep/video/complete.json').exists():
                    flows(folder)
                    print(r['scene'],flush=True)
                    pending.remove(r)
            if pending:time.sleep(8)
    if sys.argv[1]=='dev':
        for r in rows(False):runw(False,r,devmodes)
    if sys.argv[1]=='score':
        from key20_score import score
        score(False,devmodes,'screen_dev')

