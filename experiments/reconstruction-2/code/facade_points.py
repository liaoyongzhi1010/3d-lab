"""Second conditioning input uses the same camera path and source depth. No reference RGB."""
import prepare as p
import frontpoints as front
import sys
from facade_data import spec,out,name
def setup(n):
    sp=spec(n)
    k=sp["scene"]
    p.cfg.update(sp)
    p.gen,p.held=sp["trajectory"],sp["holdout"]
    p.scenes[k]=("validation",sp["shard"])
    p.cfg["version"]=name+"-frontpoints-v1"
    return k,out/k,out.parent/p.cfg["version"]/k

if __name__=="__main__":
    front.setup=setup
    front.generate(int(sys.argv[2]),sys.argv[1])
