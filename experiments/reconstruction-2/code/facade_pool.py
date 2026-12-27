"""Acquire additional development shards and inspect camera tracks plus RGB at time 0 only."""
import subprocess,hashlib,json,sys,torch,pickle,gzip
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import prepare as p
rep=p.root/"results/facade15/reports"
def fetch():
    base="https://huggingface.co"
    repo="datasets/yiren-lu/re10k_pixelsplat"
    rows=json.loads(subprocess.check_output(["curl","-fsSL",base+"/api/"+repo+"/tree/main/test?limit=15"]))
    for n in range(3,11):
        r=next(e for e in rows if e["path"]==f"test/{n:06d}.torch")
        dest=p.data/f"test{n}.torch"
        if not dest.exists():
            tmp=p.root/"tmp"/f"facade15-shard{n}.part"
            subprocess.run(["curl","-fsSL","--retry","2","--max-time","150",base+"/"+repo+"/resolve/main/"+r["path"],"-o",str(tmp)],check=True)
            assert hashlib.sha256(tmp.read_bytes()).hexdigest()==r["lfs"]["oid"]
            tmp.rename(dest)
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==r["lfs"]["oid"]
        print(n,r["size"],flush=True)
def inspect():
    meta=pickle.load(gzip.open(p.data/"test.pickle.gz"))
    used=set()
    keep=[]
    for sh in range(11):
        if not (p.data/f"test{sh}.torch").exists():continue
        for e in torch.load(p.data/f"test{sh}.torch",map_location="cpu",weights_only=True):
            k=e["key"]
            if sh<3:used.add(e["url"])
            if e["url"] in used or k not in meta:continue
            m=meta[k]
            N=min(len(m["poses"]),len(e["images"]),120)
            if N<29:continue
            p.ids=list(range(N))
            _,T,K=p.camera(m)
            angles=np.degrees(np.arccos(np.clip((T[:,:3,:3].trace(axis1=1,axis2=2)-1)/2,-1,1)))
            ids=np.where((np.arange(N)>=28)&(angles>=11.5)&(angles<=19))[0]
            if not len(ids):continue
            j=int(ids[np.argmin(abs(angles[ids]-15))])
            if not np.array_equal(e["timestamps"][:j+1].numpy(),m["timestamps"][:j+1]):continue
            if np.abs(np.diff(angles[:j+1])).sum()>1.35*angles[j] or not 205<K[0,0,0]<650:continue
            used.add(e["url"])
            keep.append(([k,sh,j,round(float(angles[j]),2)],p.frame(e,0)))
    print("eligible",len(keep))
    board=Image.new("RGB",(5*213,((len(keep)+4)//5)*161),"white")
    draw=ImageDraw.Draw(board)
    for i,((k,sh,j,ang),im) in enumerate(keep):
        x,y=i%5*213,i//5*161
        board.paste(im.resize((209,131)),(x,y))
        draw.text((x+2,y+132),f"{i}    {ang}°    {k[:7]}",fill="black",font=ImageFont.truetype("cache/priqa/sc.ttf",15))
    board.save(rep/"extra.jpg",quality=85)
    (rep/"pool.json").write_text(json.dumps([r for r,im in keep],indent=1)+"\n")
if __name__=="__main__":
    if "fetch" in sys.argv:fetch()
    inspect()
