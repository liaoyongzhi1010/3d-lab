"""Pick a single coefficient using only the development split; persist audit metadata."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
from final_tracks import reports, paths, freeze
def readfile(file):
    with file.open() as f:return list(csv.DictReader(f))
def decide():
    dev=readfile(reports/"held_dev_macro.csv")
    scores={r["group"]:[float(r[k]) for k in ("psnr","ssim","lpips")] for r in dev
            if r["view"]=="held" and r["region"]=="new" and int(r["scenes"])==7}
    cand=[g for g in scores if g.startswith("D_")]
    assert len(cand)==3
    a=scores["A"]
    valid=[g for g in cand if scores[g][0]>=a[0] and scores[g][1]>=a[1]]
    if valid:chosen=min(valid,key=lambda g:scores[g][2])
    else:
        ranks={g:sum(sorted(cand,key=lambda z:scores[z][m]*s).index(g) for m,s in enumerate([-1,-1,1])) for g in cand}
        chosen=min(cand,key=lambda g:(ranks[g],scores[g][2]))
    return chosen.split("_")[1],scores
if __name__=="__main__":
    level,scores=decide()
    ids=list(map(int,(reports/"chosen.txt").read_text().split()))
    assert len(ids)==10 and not (reports.parents[2]/"data/evaluation/single15").exists()
    files=[reports/x for x in ["chosen.txt","coverage.json","scenes.json","held_dev_macro.csv"]]
    files+=[Path(__file__).with_name(f) for f in ["single_fit.py","single_extra.py","single_score.py","single_freeze.py","final_video.py"]]
    out=dict(level=level,indices=ids,scores=scores,
          primary="held/new",secondary=["held/full","held/visible","held/edge","source/full"],
          sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    freeze(reports/"lock.json",json.dumps(out,indent=2)+"\n")
    freeze(reports/"level.txt",level+"\n")
    print(out)
