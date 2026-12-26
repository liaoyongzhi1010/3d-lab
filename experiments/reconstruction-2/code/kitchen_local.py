"""Restrict video supervision to the interior of newly visible regions."""
import json, time, sys
import numpy as np
from kitchen20 import key, spec, d, gen, held

def masks():
    from gate import read, project
    t = time.monotonic()
    out = d/"gates"
    out.mkdir(exist_ok=True)
    a = np.load(d/"poses.npz")
    src = read(d/"source.png")
    depth = np.load(d/"depth_layers.npy")[0]
    table = {}
    for i in gen[1:]+held:
        _,seen,edge = project(src,depth,a["K"][0],a["K"][i],a["T"][i])
        local = ~seen & ~edge
        use = (i in gen and local.mean()>=spec["minimum_area"])
        table[i] = dict(uncovered=float((~seen).mean()),interior=float(local.mean()),used=bool(use))
        np.savez_compressed(out/f"{i:02}.npz",local=(local & use).astype("f"),seen=seen,edge=edge)
    (out/"timing.json").write_text(json.dumps(dict(seconds=time.monotonic()-t,areas=table),indent=2))
    print("Video-supervised frames:",sum(x["used"] for x in table.values()),"endpoint",table[gen[-1]])

if __name__=="__main__":
    if sys.argv[1]=="masks":
        masks()
    elif sys.argv[1]=="fit":
        import optimize
        optimize.run(key,"local",local_only=True,extra_views=[gen[-1]],minimum_free=48000)
    else:
        raise ValueError(sys.argv[1])
