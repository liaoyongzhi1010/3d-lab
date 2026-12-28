"""Freeze three disjoint masks from the initial model only. No target photo reads."""
from hq25_render import rows,base as vids,prev,root,digest,Image,np,json,sys,Path
from hq25_post import center,pack
from detail20_run import paths
from detail20_anchor import density
from key20_size import sigma
from width_masks import project,f
from gate import temporal
from structure_front import old_depth
from width_fit import wide
from key20_sweep import load
import torch,cv2
cv2.setNumThreads(2)
base=root/'results/stretch3'
base.mkdir(exist_ok=True)
regions={13:(328,204),30:(74,4),38:(41,74)}
def cases():
    return [next(r for r in rows if r['n']==n) for n in regions]
def setup(r):
    n=r['n'];k=r['scene']
    src=prev/'init'/k;old=vids/k
    d=base/k;d.mkdir(exist_ok=True)
    c=np.load(old/'poses.npz')
    kk=list(c['center']);tt=list(c['T'])
    other=next(z for z in json.loads((prev/'aux.json').read_text()) if z['scene']==k)
    kk.append(np.array(other['K']));tt.append(np.array(other['T']))
    assert np.allclose(kk[24],r['K']) and np.allclose(tt[24],r['T'])
    assert min(np.linalg.norm(t-tt[25]) for t in tt[:25])>1.e-5
    return d,src,old,kk,tt,other
def arr(model,K,T):
    return f.render(model,K,T).detach().permute(1,2,0).cpu().numpy().clip(0,1)
def store(model,K,T,dir,g):
    for j in [0,24,25]:
        f.save(f.render(model,K[j],T[j]),dir/f'{g}_{j}.png')
def partition(vis,edge,rho,size,alpha,limit):
    # 0 observed, 1 at-risk or boundary, 2 unsupported interior
    label=np.ones(vis.shape,np.uint8)
    label[vis&~edge&(rho>=.6)&(size<=limit)&(alpha>=.9)]=0
    label[~vis&~edge]=2
    return label
@torch.no_grad()
def prepare(r):
    d,src,old,K,T,other=setup(r)
    if (d/'ready.json').exists():return
    tick=f.start('build masks',4800)
    model=load(src)
    z=np.load(src/'wide_depth.npy')
    z[:,28:-28]=np.load(paths(r['n'],False)[1]/'depth_layers.npy')[0]
    raw=f.rgb(src/'wide.png')
    meta=json.loads((old/'video/complete.json').read_text())
    assert meta['pose']==digest(old/'poses.npz')
    assert meta['sha']==digest(old/'video/raw.npy') and meta['seed']==123
    assert digest(src/'wide.pt')==json.loads((old/'condition.json').read_text())['model_sha']
    sc0,alpha0=sigma(model,K[0],T[0])
    limit=float(np.quantile(sc0[alpha0>.9],.90))
    store(model,K,T,d,'W')
    assert np.abs(np.asarray(Image.open(d/'W_24.png'),int)-np.asarray(Image.open(prev/r['scene']/'W.png'),int)).max()<=1
    a=raw[:,28:-28]
    log=[]
    for i in range(1,26):
        _,s,e=project(raw,z,K[0],K[i],T[i])
        rho=density(K[i],T[i],K[0],z)
        size,alpha=sigma(model,K[i],T[i])
        reg=partition(s,e,rho,size,alpha,limit)
        w=arr(model,K[i],T[i])
        rec=dict(reg=reg,W=pack(w),rho=rho.astype('float16'),size=size.astype('float16'),alpha=alpha.astype('float16'))
        if i<=24:
            v=center(old/'video'/f'{i:02}.png')
            assert (reg==0).sum()>500
            bias=np.median((v-w)[reg==0],axis=0).clip(-.15,.15)
            col=np.clip(v-bias,0,1)
            stable=temporal(col[:,:,::-1],a[:,:,::-1])
            a=col
            rec.update(V=pack(v),U=pack(col),stable=pack(stable))
            if i==24:
                Image.fromarray(pack(v)).save(d/'Video.png')
                np.save(d/'depth.npy',old_depth(model,K[i],T[i]))
        if i in [24,25]:
            colors=np.uint8([[42,141,181],[237,142,31],[158,75,177]])
            Image.fromarray(colors[reg]).save(d/f'region_{i}.png')
        np.savez(d/f'{i}.npz',**rec)
        counts=np.bincount(reg.ravel(),minlength=3)
        log.append([i,*counts.tolist()])
    np.savez(d/'cameras.npz',K=K,T=T)
    f.report(tick,d/'ready.json',scene=r['scene'],n=r['n'],source=digest(src/'wide.pt'),video=meta['sha'],pose=meta['pose'],limit=limit,counts=log,
        n_gaussians=len(model['xyz']),crop=regions[r['n']],degrees=[r['angle'],other['angle']],seed=123,sha=digest(Path(__file__)))
if __name__=='__main__':
    for r in cases():prepare(r)
