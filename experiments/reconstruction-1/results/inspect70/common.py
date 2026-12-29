from pathlib import Path
import os,sys,json,time,math,hashlib
import numpy as np
from PIL import Image
home=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def write(p,data):
    p=Path(p);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def grid(a):return a.reshape(3,2,320,320,-1).transpose(0,2,1,3,4).reshape(960,640,-1)
def cut(a):return a.reshape(3,320,2,320,-1).transpose(0,2,1,3,4).reshape(6,320,320,-1)
plan=read(home/'plan.json')
def iou(m,n):
    return float(np.logical_and(m,n).sum()/max(np.logical_or(m,n).sum(),1))
def threshold(src,alpha):
    # Same opacity cutoff for every view, tie -> closest to the existing 0.5.
    m=np.asarray(src.convert('RGBA').getchannel('A'),dtype='f').reshape(320,2,320,2).mean((1,3))>127.5
    assert alpha.shape==m.shape and m.any()
    vals=[(round(i*.05,2),iou(m,alpha>round(i*.05,2))) for i in range(2,19)]
    t,after=max(vals,key=lambda kv:(kv[1],-abs(kv[0]-.5)))
    return dict(t=t,before=vals[8][1],after=after)
def encode(z,a,t):
    out=np.zeros((6,320,320,4),'uint8')
    for d,im,m in zip(z,out,a>t):
        x=d[m]
        assert x.size and np.all(np.isfinite(x)) and x.min()>0 and x.max()>x.min()
        im[m,:3]=np.round(255*(x-x.min())/(x.max()-x.min())).clip(0,255).astype('uint8')[:,None]
        im[m,3]=255
    return grid(out)
def stat(i):return read(home/'data'/i/'meta.json')
