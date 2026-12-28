"""Run the same offline edge test on all extensions, checking the overlap."""
from unittest.mock import patch
import single_key_review as ev
from region500_metrics import load, dump
from single_score import rep

def destination(path,rows):
    outfile=path.with_name(path.name.replace("key_edges","edge_all").replace("edge_all_macro","edge_all"))
    dump(outfile,rows)
    if path.name=="key_edges_macro.csv":
        for r in load(path):assert r in load(outfile)
if __name__=="__main__":
    ev.fg.level="60"
    assert all((rep/("held_"+name+"_deltas.csv")).exists() for name in ["matched","capacity","key","target"])
    with patch.object(ev,"variants",ev.variants+["KTarget","DenseD","SameB","SameC"]),patch.object(ev,"dump",destination),patch.object(ev,"save",lambda *args:None):
        ev.edges()
