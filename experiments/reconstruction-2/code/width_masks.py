"""First-frame projection. Same z-buffer, wider horizontal bounds; no reference RGB."""
from width_source import out,f,idx,root
import sys,time,cv2,numpy as np,json,hashlib
from unittest.mock import patch
import gate
rep=out/'reports'
rep.mkdir(exist_ok=True)
def camera(k,test):
    if test:
        records=json.loads((root/'results/single15/review/cameras.json').read_text())
        row=next(r for r in records if r['scene']==k)
        if row['frame']>0:return [(row['frame'],np.array(row['K']),np.array(row['T']))]
    return []
def project(src,z,K0,K,T):
    y,x=np.mgrid[:320,:568].astype('f')
    c0,c1=K0.copy(),K.copy()
    c0[0,2]+=28
    c1[0,2]+=28
    # Last channel codes actual frame-zero side evidence.
    rgb=src.copy()
    rgb[...,2]=((x<28)|(x>=540))
    with patch.multiple(gate,W=568,xx=x,yy=y):
        proj,seen,edge=gate.project(rgb,z,c0,c1,T)
    return proj[:,28:-28,2]>.5,seen[:,28:-28],edge[:,28:-28]
def prepare(n,test):
    k,b,d,a,gen,held=f.paths(n,test)
    loc=out/k
    tic=time.monotonic()
    while not (loc/'ready.json').exists():time.sleep(2)
    m=loc/'masks'
    m.mkdir(exist_ok=True)
    if (m/'complete.json').exists():return
    src=f.rgb(loc/'wide.png')
    z=np.load(loc/'wide_depth.npy')
    assert src.shape==(320,568,3) and z.shape==(320,568)
    f.check(b,a,gen,held)
    z[:,28:-28]=np.load(b/'depth_layers.npy')[0]
    for i,K,T in [(j,a['K'][j],a['T'][j]) for j in gen+held]+camera(k,test):
        side,seen,edge=project(src,z,a['K'][0],K,T)
        if i==0:
            assert seen.all() and not side.any()
            continue
        old=d if i<=gen[-1] else root/'results/single15/review'/k
        mask=np.load(old/f'{i:02}.npz')
        new=mask['new']
        support=new&side&seen&~edge
        unseen=new&~seen&~edge
        ambiguous=new&~(support|unseen)
        assert np.all((support.astype(int)+unseen+ambiguous)==new)
        np.savez_compressed(m/f'{i:02}.npz',support=support,unseen=unseen,ambiguous=ambiguous,
                            original=new,visible=mask['visible'],edge=mask['edge'])
    (m/'complete.json').write_text(json.dumps(dict(scene=k,seconds=time.monotonic()-tic)))
    print('masks',k,flush=True)
if __name__=='__main__':
    test=sys.argv[1]=='test'
    for n in idx(test):prepare(n,test)
