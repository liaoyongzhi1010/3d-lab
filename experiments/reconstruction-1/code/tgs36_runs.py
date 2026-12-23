"""Projection diagnostics only, never used as a conditioning signal."""
from tgs36_eval import D,focus,save,regions
from PIL import Image
import numpy as np,sys
def intervals(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    return [(int(a),int(b)) for a,b in edges if b-a>=3]
def inspect(c,file):
    x=np.array(Image.open(file).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
    m=regions(x,c)
    out={}
    for j in ([2,4,6] if c=='T10' else [1,4]):
        # A projection with merged legs can give one run for two parts.
        a=m[j-1]
        y=np.where(a.sum(1)>5)[0]
        h=y.max()-y.min()+1
        scans=range(int(y.min()+h*.47),int(y.min()+h*.67)+1)
        counts=[len(intervals(a[i])) for i in scans]
        out[j]=dict(median=float(np.median(counts)),lo=min(counts),hi=max(counts))
    return out
if __name__=='__main__':
    rows=[]
    for c in focus:
        for name in ['GT']+[a+str(i) for i in [42,123,2026] for a in sys.argv[1] if a not in 'HI' or c=='T10']:
            p=D/c/(name+'.png')
            if name=='GT':p=D.parent/'depth34'/c/'GT.png'
            result=inspect(c,p)
            for v,record in result.items():rows.append(dict(case=c,method=name,view=v,**record))
            print(c,name,' '.join(str(r['median']) for r in result.values()))
    save('runs',rows)
