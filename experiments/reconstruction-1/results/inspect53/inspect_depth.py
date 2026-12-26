"""Read-only TGS diagnostic. The two indicators take no inputs from the photographs or ground truth."""
from mv41_base import *
from pipeline import cameras
import cv2
cv2.setNumThreads(1)
folder=Path('data');folder.mkdir(exist_ok=True)

def indicators(depth,mask,alpha):
    E,K=cameras()
    weak=1.-np.clip(alpha,0,1)
    near=[cv2.erode(np.where(m,d,np.float32(1e5)),np.ones((3,3),'uint8')) for d,m in zip(depth,mask)]
    conflicts=np.zeros_like(mask,dtype='uint8')
    for i in range(6):
        y,x=np.where(mask[i])
        uv=np.stack((x+.5,y+.5,np.ones(len(x))),1)
        xyz=((uv@np.linalg.inv(K[i]).T)*depth[i,y,x,None]-E[i,:3,3])@E[i,:3,:3]
        for j in range(6):
            if i==j:continue
            q=(xyz@E[j,:3,:3].T+E[j,:3,3])@K[j].T
            z=q[:,2]
            u,v=np.floor(q[:,:2]/z[:,None]).astype('i').T
            inside=(z>.05)&(u>=0)&(u<320)&(v>=0)&(v<320)
            # A surface behind a closer occluder is permitted.
            bad=inside&(z+2*z/K[j,0,0]<near[j][v.clip(0,319),u.clip(0,319)])
            conflicts[i,y[bad],x[bad]]+=1
    return weak,conflicts

for i in ('X082','N10','N24'):
    a=Path(os.environ['PRE'])/i
    d=a if (a/'raw.npz').exists() else Path(os.environ['OLD'])/i
    f=read(a/'F.json')
    assert sha(d/'raw.npz')==f['weights'] and sha(a/'raw.png')==f['depth'] and sha(a/'input.png')==f['input']
    with np.load(d/'raw.npz') as z:
        pred=z['depth'].astype('f');m=z['mask'].astype(bool);alpha=z['alpha'].astype('f')
    assert pred.shape==(6,320,320) and np.array_equal(alpha>.5,m)
    weak,bad=indicators(pred,m,alpha)
    # Only evaluate the frozen estimates below this line.
    path={'X082':R/'report/depth35/W118/gt.npz','N10':a/'truth.npz','N24':Path(os.environ['PREV'])/i/'truth.npz'}[i]
    with np.load(path) as z:
        if 'view' in z:
            assert np.allclose(z['view'],cameras()[0]) and np.allclose(z['K'],cameras()[1])
        t=z['mask'].astype(bool);gt=z['depth'].astype('f')
    assert np.array_equal(t,grid(a/'gt-mask.png')[...,0]>0) and gt.shape==pred.shape
    assert np.isfinite(gt[t]).all() and np.isfinite(pred[m]).all()
    dest=folder/i;dest.mkdir(exist_ok=True)
    shutil.copyfile(a/'input.png',dest/'input.png')
    np.savez_compressed(dest/'fields.npz',tgs=np.ascontiguousarray(np.where(m,pred,0),dtype='<f4'),
          gt=np.ascontiguousarray(np.where(t,gt,0),dtype='<f4'),alpha=np.ascontiguousarray(alpha,dtype='<f4'),
          conflicts=np.ascontiguousarray(bad,dtype='uint8'),view=cameras()[0],K=cameras()[1])
    dump(dest/'source.json',dict(id=i,truth=str(path.relative_to(LAB)),raw=str((d/'raw.npz').relative_to(LAB)),input=f['input'],
          depth=f['depth'],sha_raw=f['weights'],sha_truth=sha(path),sha_archive=sha(dest/'fields.npz'),
          sha_gs=sha(d/'gs_raw.npz'),sha_script=sha(Path(__file__))))
    print(i,int(m.sum()),int((m&~t).sum()),int((m&~t&(bad>=2)).sum()),flush=True)
