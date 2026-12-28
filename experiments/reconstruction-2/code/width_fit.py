"""Same full first photograph, cached video, cameras and optimization schedule. No GT access."""
from width_masks import rep,out,root,idx,f,camera
from pathlib import Path
import numpy as np,sys,time,json,hashlib,cv2,torch
import scene as sc
sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
tags=['Equal','Self','Fixed','Cal','Guard']
def wide(pc,K,T):
    K=K.copy()
    K[0,2]+=28
    fx,fy=sc.focal2fov(K[0,0],568),sc.focal2fov(K[1,1],320)
    P=sc.getProjectionMatrix(.01,100.,fx,fy,2*K[0,2]/568-1,2*K[1,2]/320-1).cuda().T
    V=torch.as_tensor(T,dtype=torch.float32,device='cuda').T
    C=-V[3,:3]@V[:3,:3].T
    return sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,(fx,fy),(320,568),V.new_full((3,),.5),1)['render']

def targets(k,b,gen):
    loc=out/k
    inputs={}
    stats=[]
    for i in gen[1:]:
        m=np.load(loc/'masks'/f'{i:02}.npz')
        V=f.rgb(f.pcdir(b)/'video'/f'{i:02}.png')
        W=f.rgb(loc/'W'/f'{i:02}.png')
        new=m['unseen']
        seen=m['visible']
        bias=np.clip(np.median((V-W)[seen],axis=0),-.15,.15)
        U=np.clip(V-bias,0,1)
        # Use the restored strips as a probe of video reliability, fall back to adjacent observed pixels.
        support=m['support']
        if not new.any():near=seen
        else:near=seen&(cv2.distanceTransform((~new).astype('uint8'),cv2.DIST_L2,3)<35)
        probe=support if support.sum()>=300 else near if near.sum()>=300 else seen
        err=np.abs(U-W).mean(2)
        e=float(np.mean(err[probe]))
        trust=1/(1+(e/.13)**2)
        # Limit confidence when the hallucination disagrees with the probe's color distribution.
        cap=0.60*trust
        stats.append([i,int(new.sum()),int(support.sum()),int(probe.sum()),e,cap])
        inputs[i]=[f.tensor(x) for x in [W,V,U]]+[torch.as_tensor(new,device='cuda')[None],cap]
    np.savetxt(loc/'probe.csv',stats,delimiter=',',header='frame,unseen,support,probe,error,weight',comments='')
    return inputs
def target(g,W,V,U,new,cap):
    if g=='Equal':return V
    if g=='Self':return W
    if g=='Fixed':return torch.where(new,.5*(W+U),W)
    if g=='Cal':return W+cap*new*(U-W)
    if g=='Guard':return W+cap*new*.15*torch.tanh((U-W)/.15)
    raise ValueError(g)
def fit(n,test,groups):
    k,b,d,a,gen,held=f.paths(n,test)
    loc=out/k
    f.check(b,a,gen,held)
    assert (loc/'masks/complete.json').is_file()
    t=f.start('input',8500)
    K,T=a['K'],a['T']
    src=f.image(loc/'wide.png')
    assert torch.equal(src[:,:,28:-28],f.image(b/'source.png'))
    data=targets(k,b,gen)
    seq=np.random.default_rng(123)
    seq=np.concatenate([seq.permutation(gen[1:]) for _ in range(5)]).tolist()
    extra=camera(k,test)
    if test and extra and not (loc/'W'/f'{extra[0][0]:02}.png').exists():
        pc=torch.load(loc/'wide.pt',weights_only=True,map_location='cuda')
        for j,ki,ti in extra:f.save(f.render(pc,ki,ti),loc/'W'/f'{j:02}.png')
    setup=time.monotonic()-t
    for tag in groups:
        dest=loc/tag
        dest.mkdir(exist_ok=True)
        if (dest/'stats.json').exists():
            assert json.loads((dest/'stats.json').read_text())['sha']==sha
            continue
        tick=f.start('fit',7500)
        pc=torch.load(loc/'wide.pt',weights_only=True,map_location='cuda')
        xyz=pc['xyz'].detach().clone()
        pc['opacity']=torch.logit(pc['opacity'],eps=1e-6)
        pc['scaling']=pc['scaling'].clamp_min(1e-8).log()
        opt=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=f.settings['lr'][name]) for name,x in pc.items()],eps=1.e-8)
        ys={i:target(tag,*v) for i,v in data.items()}
        with (dest/'trace.csv').open('w') as log:
            print('step,frame,source,aux',file=log)
            for step,i in enumerate(seq,1):
                opt.zero_grad(set_to_none=True)
                model=f.decode(pc)
                main=f.residual(wide(model,K[0],T[0]),src).mean()
                aux=f.residual(f.render(model,K[i],T[i]),ys[i]).mean()
                loss=main+.5*aux
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                with torch.no_grad():pc['xyz'].lerp_(xyz,.07)
                print(step,i,main.item(),aux.item(),sep=',',file=log)
        with torch.no_grad():
            model=f.decode(pc)
            assert all(torch.isfinite(x).all() for x in model.values())
            for i in [0,gen[-1]]+held:f.save(f.render(model,K[i],T[i]),dest/f'{i:02}.png')
            for j,ki,ti in extra:f.save(f.render(model,ki,ti),dest/f'{j:02}.png')
            f.save(ys[gen[-1]],dest/'target.png')
            torch.save({key:x.cpu() for key,x in model.items()},dest/'final.pt')
        f.report(tick,dest/'stats.json',scene=k,group=tag,seed=123,added=0,steps=len(seq),count=len(xyz),shared_input_seconds=setup,sha=sha)
if __name__=='__main__':
    split=sys.argv[1]
    test=split=='test'
    groups=sys.argv[2:] or tags
    if test:
        lock=json.loads((rep/'lock.json').read_text())
        assert lock['sha']==sha and groups==lock['groups']
    for n in idx(test):fit(n,test,groups)
