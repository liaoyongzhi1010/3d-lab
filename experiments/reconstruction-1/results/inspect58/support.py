"""K ablation: replace the 6px interior check with a second projection of the shared surface."""
from shared import *
from gate import foreground,align,disk
from ablate import relaxed
from pipeline import cameras
import cv2
def verify(i,candidates):
    p=root.parent/'inspect57'/'gen'/i/'confidence.npz'
    assert sha(p)==read(p.with_name('record.json'))['result']
    with np.load(p) as z:depth=z['tgs']
    E,K=cameras()
    answer=np.zeros_like(candidates)
    # Half an 8px latent cell as projection tolerance.
    ex=[cv2.dilate(m.astype('uint8'),disk(4)) for m in candidates]
    for v,g in enumerate(candidates):
        y,x=np.where(g)
        if not len(x):continue
        d=depth[v,y,x]
        assert np.all(d>0)
        xyz=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K[v]).T
        xyz=(xyz*d[:,None]-E[v,:3,3])@E[v,:3,:3]
        hit=np.zeros(len(x),bool)
        for j in range(6):
            if j==v:continue
            uvz=(xyz@E[j,:3,:3].T+E[j,:3,3])@K[j].T
            u,t=np.floor(uvz[:,:2]/uvz[:,2:]).astype(int).T
            ok=(uvz[:,2]>.05)&(u>=0)&(u<320)&(t>=0)&(t<320)
            hit[ok]|=ex[j][t[ok],u[ok]]>0
        n,labels,st,_=cv2.connectedComponentsWithStats(g.astype('uint8'),connectivity=8)
        keep=np.bincount(labels[y,x],weights=hit,minlength=n)>=.35*st[:,4]
        keep[0]=False
        answer[v]=keep[labels]
    return answer
def prepare(i):
    d=root/'confirm'/i;d.mkdir(exist_ok=True,parents=True)
    src,meta=reference(i)
    assert sha(src/'A.png')==read(src/'A.json')['rgb']
    assert meta['seed']==read(src/'A.json')['seed']
    cond=grid(np.array(Image.open(src/'raw.png').convert('RGBA')))
    m=(cond[:,:,:,3]>127).astype('uint8')
    a=grid(np.array(Image.open(src/'A.png').convert('RGB')))
    pair=[align(foreground(img),t) for img,t in zip(a,m)]
    masks=np.stack([p[0] for p in pair])
    reg=np.array([p[1] for p in pair])
    gaps=np.stack([relaxed(y,t) if s>=.7 else np.zeros_like(t,bool) for y,t,s in zip(masks,m,reg)])
    gaps=verify(i,gaps)
    # Pool before dilation, so very fine openings still occupy a cell. One cell=8px.
    tile=gaps.reshape(6,40,8,40,8).mean((2,4))>=.125
    tile=np.stack([cv2.dilate(z.astype('uint8'),disk(2)) for z in tile])
    gate=np.array([cv2.GaussianBlur(z.astype('f'),(5,5),.85) for z in tile])
    coeff=.75*(1-gate)
    assert coeff.min()>=-1e-6 and coeff.max()<=.750001
    np.save(d/'strength.npy',coeff.astype('f'))
    np.savez_compressed(d/'gate.npz',gate=gate,aligned=masks,gaps=gaps)
    dump(d/'prep.json',dict(id=i,code=sha(Path(__file__)),raw=sha(src/'raw.png'),A=sha(src/'A.png'),seed=meta['seed'],
        strength=sha(d/'strength.npy'),occupancy=m.sum((1,2)).tolist(),gaps=gaps.sum((1,2)).tolist(),
        registration=reg.tolist(),avg=coeff.mean((1,2)).tolist(),affected=(gate>.5).sum((1,2)).tolist()))
if __name__=='__main__':
    for i in all_ids():prepare(i)
