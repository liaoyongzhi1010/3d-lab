"""Preserve original trajectory, seed and first frame. Reuse already generated clips."""
import sys
import prepare as p
import frontpoints as front
from frontpoints_dev import version, define,pool


def setup(n):
    k,j,_=pool[n]
    spec=define(k,j)
    p.cfg.update(spec)
    p.scenes[k]=("validation",2)
    p.cfg["version"]=version+"-frontpoints-v1"
    return k,p.root/"results"/version/k,p.root/"results"/p.cfg["version"]/k


if __name__=="__main__":
    front.setup=setup
    front.generate(int(sys.argv[2]),sys.argv[1])
