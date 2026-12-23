"""Six-image consistency checks only. No TGS depth or GT enters this audit."""
from den39_plan import *
from real37_eval import mask,agreement
import numpy as np,cv2,csv
def img(p):
    return np.asarray(Image.open(p).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
def regions(m,connectivity=8):
    n,labels,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=connectivity)
    return sorted(stats[1:].tolist(),key=lambda x:-x[-1])
def row(c,tag):
    d=D/c
    s=read(d/(tag+'.json'))
    assert s['rgb']==sha(d/(tag+'.png')) and (s.get('reference') or s.get('input'))==sha(d/'input.png')
    out=d/(tag+'-rays.png')
    masks=[mask(v) for v in img(d/(tag+'.png'))]
    scores,panel=agreement(masks)
    Image.fromarray(panel).save(out)
    bad=(panel[:,:,0]==255).reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,320,320)
    for i,(m,b,diag) in enumerate(zip(masks,bad,scores)):
        assert abs(b.sum()/m.sum()-diag['err1'])<1e-7
        gaps=[h for h in regions(~m,4) if h[0]>0 and h[1]>0 and h[0]+h[2]<320 and h[1]+h[3]<320]
        assert sum(q[-1]>=90 for q in gaps)==diag["holes"]
        biggest=max([q[-1] for q in gaps]+[0])
        x,y,w,h,pixels=(regions(b) or [[0]*5])[0]
        yield dict(group=group(c),obj=c,arm=tag[0],seed=int(tag[1:]),view=i+1,
             fg=int(m.sum()),unsupported=int(b.sum()),largest=pixels,x=x,y=y,w=w,h=h,
             largest_gap=biggest,**diag)
if __name__=='__main__':
    rows=[]
    for c in CASES:
        for tag in ['A42','B42','G42','K42','B123','G123','K123']:rows.extend(row(c,tag))
        print(c, len(rows),flush=True)
    assert len(rows)==756
    with (D/'rays.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
