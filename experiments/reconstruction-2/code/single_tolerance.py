"""Exploratory sensitivity to match radius; no fitting or parameter selection."""
import single_figures as fg
from region500_metrics import dump,cuts,load
import cv2,numpy as np
cv2.setNumThreads(1)
fg.level="60"
rows=[]
for n in fg.idx:
    k,b,d,a,gen,held=fg.paths(n)
    for i in held:
        mask=cv2.erode(np.uint8(fg.regions(d,i)["new"]),np.ones((5,5),np.uint8)).astype(bool)
        def contours(g):
            gray=np.asarray(fg.shots(n,i,g).convert("L"))
            e=cv2.Canny(gray,40,90,L2gradient=True).astype(bool)&mask
            return e,cv2.distanceTransform(np.uint8(~e),cv2.DIST_L2,5)
        truth,t=contours("GT")
        for g in ["A","B","C","D","KBase","KVideo","KHalf","KBand","KTarget","SameB","SameC"]:
            pred,p=contours(g)
            for r in [0,1,2,4]:
                precision=(pred&(t<=r)).sum()/max(1,pred.sum())
                recall=(truth&(p<=r)).sum()/max(1,truth.sum())
                rows.append(dict(scene=k,frame=i,group=g,radius=r,precision=precision,recall=recall,
                                 density=pred.sum()/max(1,mask.sum()),gt_density=truth.sum()/max(1,mask.sum()),
                                 f1=2*precision*recall/max(1e-12,precision+recall)))
def mean(rs):return {m:np.mean([r[m] for r in rs]) for m in ("precision","recall","density","gt_density","f1")}
scenes=[dict(**key,**mean(rs)) for key,rs in cuts(rows,["scene","group","radius"])]
previous=load(fg.rep/"key_edges_scenes.csv")
for ref in previous:
    if ref["view"]!="held" or ref["group"]=="Prior":continue
    check=next(s for s in scenes if s["radius"]==2 and s["scene"]==ref["scene"] and s["group"]==ref["group"])
    assert abs(float(ref["f1"])-check["f1"])<1e-8
macro=[]
for key,rs in cuts(scenes,["group","radius"]):
    wins={}
    for g in ["A","B"]:
        baseline={s["scene"]:s["f1"] for s in scenes if s["group"]==g and s["radius"]==key["radius"]}
        wins["wins_"+g]=sum(r["f1"]>baseline[r["scene"]] for r in rs)
    macro.append(dict(**key,**mean(rs),**wins))
for suffix,data in [("views",rows),("scenes",scenes),("macro",macro)]:dump(fg.rep/("tolerance_"+suffix+".csv"),data)
print([r for r in macro if r["group"]=="KHalf"])
