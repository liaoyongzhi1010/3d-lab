"""Preselect by geometry only, before video generation or reference decoding."""
from facade_data import tracks,paths,reports
import numpy as np,json
rows=[]
for n in range(len(tracks)):
    k,b,d,a,gen,held=paths(n)
    area=[int(np.load(d/f"{j:02}.npz")["new"].sum()) for j in held]
    rows.append(dict(scene=k,n=n,new_pixels=area,eligible=bool(min(area)>=.08*320*512)))
    print(n,tracks[n][-1],area,flush=True)
chosen=[r["n"] for r in rows[3:] if r["eligible"]][:3]
(reports/"coverage.json").write_text(json.dumps(rows,indent=2)+"\n")
(reports/"selected.txt").write_text(" ".join(map(str,chosen))+"\n")
assert chosen
