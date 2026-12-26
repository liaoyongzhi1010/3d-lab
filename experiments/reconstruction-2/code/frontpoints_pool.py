"""Additional development pool, read only frame zero plus camera tracks. Exclude original splits by key and source URL."""
import gzip,pickle,json
import prepare as p
import torch,numpy as np
from PIL import Image,ImageDraw,ImageFont
out=p.root/"results/frontpoints-validation"
out.mkdir(exist_ok=True)
meta=pickle.load(gzip.open(p.data/"test.pickle.gz"))
used=set()
items=[]
for shard in range(3):
    entries=torch.load(p.data/f"test{shard}.torch",map_location="cpu",weights_only=True)
    for e in entries:
        k=e["key"]
        if k in p.scenes:
            used.add(e["url"])
            continue
        if k not in meta:continue
        poses=meta[k]["poses"]
        n=min(len(poses),len(e["images"]),100)
        if n<29:continue
        r=poses[:n,:3,:3]@poses[0,:3,:3].T
        angle=np.degrees(np.arccos(np.clip((r.trace(axis1=1,axis2=2)-1)/2,-1,1)))
        ids=np.where((np.arange(n)>=28)&(angle>=10)&(angle<=20.5))[0]
        if len(ids)==0:continue
        j=int(ids[np.argmin(np.abs(angle[ids]-15))])
        if not np.array_equal(e["timestamps"][:j+1].numpy(),meta[k]["timestamps"][:j+1]):continue
        if np.abs(np.diff(angle[:j+1])).sum()>1.35*angle[j]:continue
        fx=meta[k]["intrinsics"][0,0]*640*512/576
        if not 200<fx<850:continue
        items.append((k,shard,e["url"],j,round(float(angle[j]),2),int(fx),p.frame(e,0)))
    del entries
selected=[]
for k,sh,url,j,ang,fx,img in items:
    if url in used:continue
    used.add(url)
    selected.append((k,sh,j,ang,fx,img))
print("eligible",len(selected),flush=True)
if selected:
    sheet=Image.new("RGB",(4*268,190*((len(selected)+3)//4)),"white")
    draw=ImageDraw.Draw(sheet)
    for i,(k,sh,j,ang,fx,img) in enumerate(selected):
        x,y=(i%4)*268,(i//4)*190
        sheet.paste(img.resize((260,162)),(x,y))
        draw.text((x,y+165),f"{i}   {k}   {ang} deg   f{fx}",fill="black",font=ImageFont.truetype("cache/priqa/sc.ttf",13))
    sheet.save(out/"pool.jpg",quality=88)
    (out/"pool.json").write_text(json.dumps([list(r[:-1]) for r in selected],indent=1))
