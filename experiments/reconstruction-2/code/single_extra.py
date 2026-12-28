"""Factor the new-region gate for the two component removals. No target RGB."""
import sys
import numpy as np
import cv2
import torch
from unittest.mock import patch
import single_fit as fit

def separate(n,level):
    k,b,d,a,gen,held=fit.paths(n,True)
    out=fit.folder(b)
    v={i:fit.rgb(fit.pcdir(b)/"video"/f"{i:02}.png") for i in gen[1:]}
    for j,i in enumerate(gen[1:],1):
        path=out/"maps"/f"factors{i:02}.npz"
        if path.exists():continue
        with np.load(out/"maps"/f"{i:02}.npz") as saved:
            flow=np.mean([fit.temporal(v[i],v[gen[l]]) for l in (j-1,j+1) if 0<l<len(gen)],axis=0)
            dist=cv2.GaussianBlur(abs(saved["base"]-v[i]).mean(2),(0,0),6)
            color=np.exp(-(dist/.22)**2)
            assert np.allclose(flow*color,saved["nei"],atol=1.e-5)
            np.savez(path,flow=flow,color=color)

def fit_all(n,level):
    k,b,d,a,gen,held=fit.paths(n,True)
    out=fit.folder(b)
    original=fit.supervise
    streams={"NoFlow":iter(gen[1:]),"NoColor":iter(gen[1:])}
    def split(group,lam,arrays):
        if group not in streams:return original(group,lam,arrays)
        i=next(streams[group])
        with np.load(out/"maps"/f"factors{i:02}.npz") as saved:
            retained=saved["color" if group=="NoFlow" else "flow"]
        replacement=torch.as_tensor(retained,device=arrays[-1].device)[None]
        return original("D",lam,(*arrays[:-1],replacement))
    keys=("B","C","D","NoSrc","NoNei","NoBase","Prior","Self","NoFlow","NoColor")
    with patch.object(fit,"supervise",split):
        fit.run(n,True,[g+"_"+level for g in keys])
if __name__=="__main__":
    op,n,level=sys.argv[1:]
    if op=="separate":separate(int(n),level)
    elif op=="run":fit_all(int(n),level)
