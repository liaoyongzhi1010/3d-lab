import numpy as np, json,hashlib,os
from pathlib import Path
P=Path(__file__).resolve().parent
ARCH=Path(os.environ.get('CH3_PROJECT',P.parent))/'inspect69/archive/inspect65'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def split(a):
    return a[...,:2400].reshape(*a.shape[:-1],3,20,2,20).swapaxes(-3,-2).reshape(*a.shape[:-1],6,20,20),a[...,2400:].reshape(*a.shape[:-1],32,32)
def kernel():
    lo=np.arange(32)[:,None]*10
    j=np.arange(20)[None,:]*16
    return np.maximum(0,np.minimum(lo+10,j+16)-np.maximum(lo,j))/16
def expand(a):
    v,r=split(a)
    k=kernel()
    return np.concatenate([k@v@k.T,r[...,None,:,:]],axis=-3)
def meanmaps():
    out=P/'maps';out.mkdir(exist_ok=True)
    for path in sorted((P/'records').glob('*/result.json')):
        t=path.parent.name;m=read(path); b=ARCH/'bases'/m['id']
        assert m['rgb']==sha(ARCH/'runs'/t/'F.png') and m['depth']==sha(b/'raw.png') and m['reference']==sha(b/'reference.png')
        if m['maximum']:
            from PIL import Image
            diff=np.abs(np.asarray(Image.open(path.parent/'replay.png'),dtype=int)-np.asarray(Image.open(ARCH/'runs'/t/'F.png'),dtype=int))
            assert diff.max()==m['maximum'] and np.isclose(diff.mean(),m['mae'])
            print('Replay difference',t,m['mae'],m['maximum'])
        for f,h in m['sha'].items():
            assert sha(path.parent/f)==h
            item=np.load(path.parent/f)
            z=item['raw'].astype('f')
            a=z[np.isin(item['steps'],m['middle'])].mean((0,1))
            assert abs(a.sum()-1)<.001
            avg=expand(a/a.sum()).astype('f')
            assert np.isclose(avg.sum(),1,atol=1e-5)
            np.savez_compressed(out/(t+'-'+f),avg=avg,roi=item['roi'],scope='5 层均值 · 第 11、15、19、23 步（从 0 计）')
    print('Maps',len(list(out.glob('*.npz'))))
if __name__=='__main__':meanmaps()
