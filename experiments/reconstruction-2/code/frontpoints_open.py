"""Paired test of the preselected open-plan kitchen with the smallest uncovered area."""
import frontpoints as front
import frontpoints_dev as dev
import prepare as p
import sys,numpy as np,torch,json
from functools import lru_cache
@lru_cache(maxsize=1)
def open_setup(case):
    assert case=="open"
    k,j,_=dev.pool[1]
    spec=dev.define(k,j)
    p.cfg.update(spec)
    p.scenes[k]=("validation",2)
    p.cfg["version"]=dev.version+"-frontpoints-v1"
    return k,p.root/"results"/dev.version/k,p.root/"results"/p.cfg["version"]/k
def diagnose():
    k,base,d=open_setup("open")
    assert all((folder/"video/complete.json").exists() for folder in [base,d])
    ref=p.data/"evaluation"/dev.version/k
    ref.mkdir(exist_ok=True,parents=True)
    e=next(e for e in torch.load(p.data/"test2.torch",weights_only=True,map_location="cpu") if e["key"]==k)
    a=np.load(base/"poses.npz")
    assert list(a["trajectory"])==p.gen and not set(p.gen)&set(p.held)
    assert (p.frame(e,0).tobytes()==p.Image.open(base/"source.png").tobytes())
    for i in p.gen[1:]:
        assert e["timestamps"][i].item()==a["timestamps"][i]
        p.frame(e,i).save(ref/f"{i:02}.png")
    import frontpoints_eval as ev
    import frontpoints_metrics as me
    from unittest.mock import patch
    ev.titles["open"]="开放式厨房"
    # The development evaluation folder has a separate namespace.
    def map_load(f):
        if f.parent==p.root/"data/evaluation"/k: f=ref/f.name
        return orig(f)
    orig=ev.load
    with patch.object(ev,"load",map_load),patch.object(me,"load",map_load):
        ev.evalcase("open")
        me.metrics("open")
if __name__=="__main__":
    front.setup=open_setup
    if sys.argv[1]=="audit":diagnose()
    else:front.generate("open",sys.argv[1])
