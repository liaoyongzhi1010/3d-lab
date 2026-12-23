"""Choose a patch based only on A's disagreement on co-visible reference pixels."""
import json,numpy as np,cv2
from conflicts import read_masks
from four_eval import covisible
from cross32 import case,IDS
def run(c):
    inp,d=case(c)
    s,t=covisible(inp.parent/'gt.npz')
    masks={tag:read_masks(d/tag/'fusion48').ravel() for tag in ('A','B','H','G')}
    disagree=masks['A'][s]^masks['A'][t]
    pair=6*(s//102400)+t//102400
    freq=np.bincount(pair[disagree],minlength=36)
    pick=int(np.argmax(freq))
    view=pair==pick
    x,y=(s%320),(s//320)%320
    count=np.zeros((320,320),np.float32)
    ids=view&disagree
    count[y[ids],x[ids]]=1
    den=cv2.boxFilter(count,-1,(43,43),normalize=False,borderType=cv2.BORDER_CONSTANT)
    j,i=np.unravel_index(den.argmax(),den.shape)
    # The region is selected from the baseline alone. Follow all GT matches in this square.
    keep=view&(abs(y-j)<=21)&(abs(x-i)<=21)
    assert keep.sum()>0
    def box(samples):
        u=samples%320;v=(samples//320)%320
        return [int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)]
    a,b=s[keep],t[keep]
    out=dict(src=int(pick//6+1),dst=int(pick%6+1),box1=box(a),box2=box(b),n=int(len(a)))
    for k,m in masks.items():
        out[k]=dict(xor=int((m[a]^m[b]).sum()),both=int((m[a]&m[b]).sum()),pair=float((m[s[view]]^m[t[view]]).mean()))
    (d/'patch.json').write_text(json.dumps(out))
    print(c,out['src'],out['dst'],len(a),out['A']['xor'],out['G']['xor'],out['G']['both'],flush=True)
if __name__=='__main__':
    for c in IDS:run(c)
