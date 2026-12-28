"""Create only source and 3D Gaussian renders. Target poses but no target RGB."""
from pathlib import Path
from hashlib import sha256
import os,sys,json,io,time
import numpy as np
from PIL import Image
root=Path(os.environ['R'])
prev=root/'results/detail20'
base=root/'results/hq25'
rows=json.loads((prev/'choices.json').read_text())
assert [a['n'] for a in rows]==[102,123,38,30,78,13]
B=np.array([[1.8,0,51.2],[0,1.8,0],[0,0,1.]])
def digest(p):return sha256(p.read_bytes()).hexdigest()
def sequence(r):
    from scipy.spatial.transform import Rotation
    k=r['scene']
    old=np.load(prev/k/'sweep/poses.npz')
    K0=old['K'][0]
    end=np.array(r['T'])
    rv=Rotation.from_matrix(end[:3,:3]).as_rotvec()
    center=-end[:3,:3].T@end[:3,3]
    t=np.arange(25)/24.
    T=np.tile(np.eye(4),(25,1,1))
    T[:,:3,:3]=Rotation.from_rotvec(t[:,None]*rv).as_matrix()
    T[:,:3,3]=-np.einsum('nij,nj->ni',T[:,:3,:3],t[:,None]*center)
    K=K0+t[:,None,None]*(np.array(r['K'])-K0)
    assert np.allclose(T[-1],end,atol=1e-6) and np.allclose(T[0],old['T'][0])
    return t,T,K,B@K

def prepare(r):
    import prepare as p,scene as sc,torch
    import cv2
    k=r['scene']
    d=base/k
    if (d/'condition.json').exists():return
    (d/'A').mkdir(parents=True,exist_ok=True)
    loc=prev/'init'/k
    t,T,K,high=sequence(r)
    i=r['start']
    item=next(x for x in torch.load(p.data/f"test{r['shard']}.torch",weights_only=True,map_location='cpu') if x['key']==k)
    assert i==0 and p.frame(item,i).tobytes()==Image.open(prev/k/'sweep/source.png').tobytes()
    first=Image.open(io.BytesIO(item['images'][i].numpy().tobytes())).convert('RGB')
    assert first.size==(640,360)
    first.resize((1024,576),Image.Resampling.LANCZOS).save(d/'source.png')
    np.savez(d/'poses.npz',T=T,K=high,center=K,t=t,B=B)
    sc.W,sc.H=1024,576
    tick=sc.start('highres',4400)
    pc=torch.load(loc/'wide.pt',weights_only=True,map_location='cuda')
    with torch.no_grad():
        for j in range(25):
            out=sc.render(pc,high[j],T[j])
            assert out.shape==(3,576,1024) and torch.isfinite(out).all()
            sc.save(out,d/'A'/f'{j:02d}.png')
    def view(p):return np.array(Image.open(p).resize((512,320),Image.Resampling.LANCZOS,box=(51.2,0,972.8,576)),float)
    src_mae=np.abs(view(d/'source.png')-view(d/'A/00.png')).mean()
    delta=np.abs(view(d/'A/24.png')-np.array(Image.open(prev/k/'W.png'),float)).mean()
    assert src_mae<12 and delta<12,(src_mae,delta)
    entries=[d/'source.png']+[d/'A'/f'{i:02}.png' for i in range(1,25)]
    sc.report(tick,d/'condition.json',scene=k,n=r['n'],seed=123,source_error_255=src_mae,
        check_W_255=delta,input_hash=sha256(b''.join(p.read_bytes() for p in entries)).hexdigest(),
        pose_sha=digest(d/'poses.npz'),source_sha=digest(d/'source.png'),model_sha=digest(loc/'wide.pt'),protocol='true frame 0 + 24 Gaussian renders; final camera at t=1')
if __name__=='__main__':
    for r in rows:
        if len(sys.argv)<2 or str(r['n']) in sys.argv[1:]:prepare(r)
