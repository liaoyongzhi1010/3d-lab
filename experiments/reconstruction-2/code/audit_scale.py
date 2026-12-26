"""Only the hall has a local Gaussian tensor. Check the proxy against cached CUDA RGB."""
from audit_supervision import weights,metrics
from gate import root,gen,read,temporal
import ctypes as ct
import numpy as np, sys, csv
from pathlib import Path

def main(base,out):
    k="20d86cff490c0c42"
    d=base/k
    if (root/"cache/layers.npz").exists():
        data=np.load(root/"cache/layers.npz")
    else:
        import torch
        data=torch.load(d/"layers.pt",map_location="cpu",weights_only=True)
    names=["xyz","rotation","scaling","opacity","features_dc","features_rest"]
    pc=np.ascontiguousarray(np.column_stack([np.asarray(data[n]).reshape(len(data[n]),-1) for n in names]),dtype="f")
    assert pc.shape==(442368,23)
    fn=ct.CDLL(str(root/"cache/audit_scale.so")).splat
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
    fn.restype=None
    a=np.load(d/"poses.npz")
    rows=[]
    for j,i in enumerate(gen[1:],1):
        K,T=[np.ascontiguousarray(a[key][i],dtype="d") for key in ("K","T")]
        z=np.zeros((320,512,7),dtype="f")
        fn(len(pc),320,512,pc.ctypes.data,K.ctypes.data,T.ctypes.data,z.ctypes.data)
        fnm=f"{i:02}.png"
        approx=np.rint(np.clip(z[:,:,:3]+.5*(1-z[:,:,3:4]),0,1)*255)
        pixels=lambda p:np.rint(read(p)[:,:,::-1]*255)
        init=pixels(d/"A"/fnm)
        sanity=np.abs(init-approx).mean()
        assert sanity<.5,sanity
        scales=z[:,:,4:]
        scores={"all":np.ones_like(z[:,:,3]),"mean_scale":scales.mean(2),"scale_product":scales.prod(2),
                "inverse_consistency":1-np.max(z[:,:,3:4]-scales,axis=2)}
        y=read(d/"video"/fnm)
        flow=np.mean([temporal(y,read(d/"video"/f"{gen[n]:02}.png")) for n in [j-1,j+1] if 0<n<len(gen)],axis=0)
        scores["inverse_times_temporal"]=scores["inverse_consistency"]*flow
        vid=pixels(d/"video"/fnm)
        gt=pixels(root/"data/evaluation"/k/fnm)
        ea,ev=[np.abs(x-gt).mean(2,dtype=float) for x in (init,vid)]
        for method,s in scores.items():
            w=weights(s,1 if method=="all" else .2)
            rows.append([k,i,sanity,method,*metrics(w,ea,ev)])
        if i==1:print("First view",rows,flush=True)
    with (out/"hall_scale.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["scene","frame","cpu_rgb_MAE","ranking","flash_MAE","video_MAE","gain","video_better","flash_better"])
        w.writerows(rows)
    print("max view MAE",max(r[2] for r in rows))
    for method in scores:print(method,np.mean([r[4:] for r in rows if r[3]==method],0))
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
