"""Post-hoc size sensitivity. Scale six silhouettes together around the fixed principal point.
Neither scale estimation nor projection uses any reference masks. Reference is evaluation only."""
import json,numpy as np,cv2
from conflicts import read_masks
from four_eval import covisible
from cross32 import IDS,case
cv2.setNumThreads(1)
def resized(m,total):
    s=np.sqrt(total/m.sum())
    mat=cv2.getRotationMatrix2D((159.5,159.5),0,float(s))
    return np.array([cv2.warpAffine(v.astype('uint8'),mat,(320,320),flags=cv2.INTER_NEAREST)>0 for v in m])
def run(c):
    inp,d=case(c)
    m={k:read_masks(d/k/'fusion48') for k in ('A','B','H','G')}
    m['A_at_G']=resized(m['A'],m['G'].sum())
    for k in ('B','H','G'):m[k+'_at_A']=resized(m[k],m['A'].sum())
    m['G_at_H']=resized(m['G'],m['H'].sum())
    ref=inp.parent/'gt.npz'
    src,dst=covisible(ref)
    with np.load(ref) as z:t=z['mask']
    out={}
    for label,arr in m.items():
        x=arr.ravel()
        out[label]=dict(area=int(arr.sum()),area_ratio=float(arr.sum()/t.sum()),
                        precision=float((arr&t).sum()/arr.sum()),recall=float((arr&t).sum()/t.sum()),
                        iou=float(((arr&t).sum((1,2))/(arr|t).sum((1,2))).mean()),
                        conflict=float((x[src]^x[dst]).mean()),both=float((x[src]&x[dst]).mean()))
    (d/'size-control.json').write_text(json.dumps(out,indent=2))
    print(c,*[round(out[k]['conflict'],4) for k in ('A','G','A_at_G','G_at_A')],flush=True)
if __name__=='__main__':
    for c in IDS:run(c)
