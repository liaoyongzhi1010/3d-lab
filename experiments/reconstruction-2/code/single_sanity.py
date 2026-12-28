"""Offline calibration on development footage only; no imports by fitting code."""
from facade_eval import references,path,paths,dump,avg,cuts,regions
import facade_eval as ev
from single_fit import DEV,folder,rgb,root
import numpy as np

if __name__=="__main__":
    ev.indices=DEV
    references("dev")
    dest=root/"results/single15/reports"
    rows=[]
    for n in DEV:
        k,b,d,a,gen,held=paths(n)
        for i in gen[-6:]:
            gt=rgb(path(n,"GT",i))
            v=rgb(path(n,"PC",i))
            err=np.abs(v-gt).mean(2)
            with np.load(folder(b)/"maps"/f"{i:02}.npz") as maps:
                prior=np.abs(maps["base"]-gt).mean(2)
                for name,key in [("visible","src"),("new","nei")]:
                    valid=regions(d,i)[name]
                    conf=maps[key][valid]
                    idx=np.argsort(conf,kind="stable")
                    m=len(idx)//5
                    assert m>0
                    low,high=idx[:m],idx[-m:]
                    for side,j in [("low",low),("high",high)]:
                        rows.append(dict(scene=k,frame=i,region=name,band=side,pixels=m,
                                confidence=conf[j].mean(),mae=err[valid][j].mean(),
                                previous=prior[valid][j].mean(),
                                closer=(err[valid][j]<prior[valid][j]).mean()))
    def mean(rs):
        return {name:float(np.mean([r[name] for r in rs])) for name in ("confidence","mae","previous","closer")}
    scenes=[dict(**key,frames=len(rs),**mean(rs)) for key,rs in cuts(rows,["scene","region","band"])]
    macro=[dict(**key,scenes=len(rs),**mean(rs)) for key,rs in cuts(scenes,["region","band"])]
    for label,data in [("views",rows),("scenes",scenes),("macro",macro)]:dump(dest/("sanity_"+label+".csv"),data)
    print(macro)
