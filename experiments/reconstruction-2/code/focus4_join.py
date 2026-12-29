"""One new surface with colour aligned to the initial scene and a soft overlap."""
from focus4_pcd import *
@torch.no_grad()
def join(d,pc,K,T,g):
    W,V,new,z,old,unobs,hidden,conf=extension(d,K,T)
    # Match slow illumination. Keep strong generated edges where original evidence is absent.
    mean=smooth(V-W,16)
    aligned=np.clip(V-.90*mean,0,1)
    front=np.maximum(.70*z,np.minimum(z,.93*old))
    missing=new|hidden(front)
    gate=smooth(missing.astype('f'),6)*np.clip((conf-.24)/.30,0,1)
    if g=='Overlap':
        gate=smooth(cv2.dilate(missing.astype('uint8'),np.ones((35,35),'uint8')).astype('f'),8)*np.clip((conf-.24)/.30,0,1)
    w=gate.clip(0,1)
    a=.16 if g=='SoftJoin' else .5
    if g!='Keep':
        orig=len(pc['xyz'])
        y,x=np.where(w>.06)
        xyz=back(front,K,T)
        pc=insert(pc,(gpu(xyz[y,x]),gpu(front[y,x]),gpu(x).long(),gpu(y).long()),aligned,K)
        pc['opacity'][orig:,0]=gpu(a*w[y,x])
    target=W+w[...,None]*(aligned-W)
    return pc,target,w
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:
            fit(r,g,init=join,steps=120,version=__file__,rate=.18)
            without(r,g)

