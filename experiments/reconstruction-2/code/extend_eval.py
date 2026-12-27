"""Offline evaluation reuses the fixed regions, LPIPS, and geometric crops."""
import sys
from unittest.mock import patch
import structure_eval as ev
from extend_inputs import R, OUT, pcdir
from wide15 import paths
import numpy as np

original=ev.folder
def where(n,g):
    if g=="P":return pcdir(paths(n)[1])/"video"
    if g in ["A","B","GT","T2","V"]:return original(n,g)
    return R/paths(n)[0]/g

if __name__=="__main__":
    tag,groups=sys.argv[2],sys.argv[3:]
    with patch.object(ev,"OUT",OUT),patch.object(ev,"folder",where):
        if sys.argv[1]=="panel":ev.panel(tag,groups)
        else:ev.evaluate(tag,groups)
