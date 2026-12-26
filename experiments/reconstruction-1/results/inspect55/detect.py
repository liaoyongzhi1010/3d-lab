"""Frozen TGS. No ground-truth inputs or class-specific detector parameters."""
import numpy as np, torch, json, sys, shutil, os, hashlib
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from pipeline import cameras
from gsplat import rasterization
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def tensor(a):return torch.as_tensor(a,dtype=torch.float32,device="cuda").contiguous()
def geom(x,o):
    xyz=x[o>=1/255].astype('float64')
    assert len(xyz)>=16
    idx=cKDTree(xyz).query(x,k=16,workers=1)[1]
    p=xyz[idx];p-=p.mean(1,keepdims=True)
    ev=np.linalg.eigvalsh(np.swapaxes(p,1,2)@p)
    total=ev.sum(1).clip(1e-15)
    return {'baseline':(ev[:,0]/total).clip(0.,1./3),
            'thick':np.sqrt(ev[:,0].clip(0.)/16),
            'spread':np.sqrt(total/16)}
@torch.inference_mode()
def draw(gs,keys):
    with np.load(gs) as a:
        score=geom(a['xyz'],a['opacity'].reshape(-1))
        x,q,s,o=[tensor(a[k]) for k in ['xyz','rotation','scale','opacity']]
    assert len(x)==16384 and o.ndim==1
    fields=tensor(np.stack([score[k] for k in keys],axis=-1))
    V,K=map(tensor,cameras());out=[]
    for E,k in zip(V,K):
        z=x@E[2,:3]+E[2,3]
        vals=torch.cat((fields,z[:,None]),1)
        r,alpha,_=rasterization(x,q,s,o,vals.contiguous(),E[None],k[None],320,320,near_plane=.05,far_plane=10.)
        y=(r[0]/alpha[0].clamp_min(1.e-8)).masked_fill(alpha[0]<=.5,0)
        out.append(y)
    a=torch.stack(out).cpu().numpy()
    assert np.isfinite(a).all() and a.min()>=0
    return {k:np.ascontiguousarray(a[...,i],dtype='<f4') for i,k in enumerate(keys+['tgs'])}
def alarm(S,M):
    result=np.zeros_like(M)
    for s,m,res in zip(S,M,result):
        ii=np.flatnonzero(m)
        order=ii[np.argsort(-s.ravel()[ii],kind='stable')]
        k=int(len(ii)*.2+.5)
        assert s.flat[order[k-1]]!=s.flat[order[k]]
        res.flat[order[:k]]=True
    return result
def main(mode):
    net=None
    assert 'A6000' in torch.cuda.get_device_name()
    dev=mode=='dev'
    ids=read(mode+'.json')
    keys=['baseline','thick','spread'] if dev else ['baseline',read('lock.json')['candidate']]
    for i in ids:
        d=Path('data')/i;d.mkdir(exist_ok=True)
        target=d/'signals.npz';meta=d/'render.json';src=d/'input.png'
        if meta.exists() and sha(target)==read(meta)['signals'] and sha(Path(__file__))==read(meta)['script']:
            print('resume',i,flush=True);continue
        if dev:
            a=Path(os.environ['PRE'])/i
            gs=(a if (a/'gs_raw.npz').exists() else Path(os.environ['OLD'])/i)/'gs_raw.npz'
            assert sha(gs)==read('../inspect54/data/'+i+'/probe.json')['gs_hash']
            shutil.copyfile(a/'input.png',src)
        else:
            gs=d/'gs_raw.npz'
            if net is None:
                from real37_geometry import model_tgs, predict
                net=model_tgs()
            assert sha(src)==read(d/'origin.json')['input']
            pred=predict(net,Image.open(src).convert('RGBA'))
            np.savez_compressed(gs,**{k:x.detach().cpu().numpy() for k,x in zip(['xyz','rotation','scale','opacity'],pred)})
        A=draw(gs,keys)
        m=A['tgs']>0
        for k in keys:alarm(A[k],m)
        if dev:
            with np.load(gs.parent/'raw.npz') as prev:
                assert np.array_equal(m,prev['mask'].astype(bool)) and np.allclose(A['tgs'][m],prev['depth'][m],atol=1.e-5)
            with np.load('../inspect54/data/'+i+'/signals.npz') as prev:
                diff=float(np.abs(prev['shape']-A['baseline']).max())
                assert diff<1e-6 and np.array_equal(alarm(prev['shape'],m),alarm(A['baseline'],m)),diff
        np.savez_compressed(target,**A)
        meta.write_text(json.dumps(dict(id=i,signals=sha(target),gs=sha(gs),input=sha(src),device=torch.cuda.get_device_name(),
            seed=42,script=sha(Path(__file__)),keys=keys,source='cached' if dev else 'fresh',n=16384),indent=2)+'\n')
        print(i,'ok',m.sum(),flush=True)
if __name__=='__main__':main(sys.argv[1])
