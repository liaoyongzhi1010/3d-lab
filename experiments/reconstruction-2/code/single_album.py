"""Native-resolution plates. Use a common rectangle from geometry only.
One plate for every camera and pair of scenes. All 20 primary rows use the last holdout.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import cv2, numpy as np, hashlib, csv, json, sys
from prepare import root
from facade_data import tracks
from single_fit import DEV
from frontpoints_dev import pool
from region500_metrics import dump
import single_figures as fg
rep=root/"results/single15/reports"
dest=rep/"album"
dest.mkdir(exist_ok=True)
fnt=ImageFont.truetype(str(root/"envs/flash/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSerif-Bold.ttf"),39)
def records():
    test=json.loads((rep/"scenes.json").read_text())
    rows=[("single15",test[int(n)]["scene"],test[int(n)]["label"]) for n in (rep/"chosen.txt").read_text().split()]
    # final_tracks rebinds facade_data.tracks after imports; the original list remains local.
    rows.extend(("facade15",tracks[i][0],tracks[i][3]) for i in DEV)
    rows.extend(("frontpoints-dev15-v1",item[0],label) for item,label in zip(pool,["窗框与书架","开放式厨房","客厅门洞"]))
    assert len({k for _,k,_ in rows})==len(rows)==20
    return rows
def region(mask):
    assert mask.any()
    _,_,info,_=cv2.connectedComponentsWithStats(mask.astype("uint8"),8)
    x,y,w,h,_=info[1+np.argmax(info[1:,-1])]
    if w>177:
        left=np.sum(mask[:,:256])>np.sum(mask[:,256:])
        if not left:x=max(x,x+w-177)
        w=177
    if w<55:
        x=max(0,min(457,x-(55-w)//2))
        w=55
    if h<88:
        y=max(0,min(232,y-(88-h)//2))
        h=88
    return (max(0,int(x)-3),max(0,int(y)-3),min(511,int(x+w)+2),min(319,int(y+h)+2))

def compose(name,items,method,title="Ours",png=False):
    page=Image.new("RGB",(2135,margin+len(items)*339-19+82),"white")
    pen=ImageDraw.Draw(page)
    rows=[]
    for r,(index,j,box) in enumerate(items):
        split,k,label=records()[index-1]
        b=root/"results"/split/k
        wide=split=="frontpoints-dev15-v1"
        d=root/"results/wide15-v1"/k if wide else b/"fit"
        gt=root/"data/evaluation"/("wide15-v1" if wide else split)/k
        with np.load(b/"poses.npz") as a:
            held=a["holdout"].tolist()
            i=held[j]
            assert len(held)==3 and i not in a["trajectory"] and i
            angle=np.degrees(np.arccos(np.clip((np.trace(a["T"][i,:3,:3])-1)/2,-1,1)))
        file=f"{i:02}.png"
        mask=np.load(d/f"{i:02}.npz")["new"]
        x,y,u,v=region(mask) if box is None else box
        assert 0<=x<u<512 and 0<=y<v<320
        paths=[b/"source.png",b/"A"/file,b/"single"/(method+"_60")/file,gt/file]
        checks=[]
        for c,path in enumerate(paths):
            im=Image.open(path).convert("RGB")
            assert im.size==(512,320)
            checks.append(hashlib.sha256(path.read_bytes()).hexdigest())
            l,t=margin+531*c,margin+339*r
            page.paste(im,(l,t))
            pen.rectangle((l-1,t-1,l+512,t+320),outline="black",width=2)
            if c in (1,2):
                pen.rectangle((l+x-2,t+y-2,l+u+2,t+v+2),outline="#f00000" if c==1 else "#41d900",width=5)
        rows.append(dict(plate=name,row=r+1,id=index,scene=k,label=label,split="test" if index<=10 else "development",
                         frame=i,angle=angle,method=method,new=mask.mean(),x=x,y=y,right=u,bottom=v,
                         source_sha=checks[0],initial_sha=checks[1],ours_sha=checks[2],gt_sha=checks[3]))
    for c,word in enumerate(["Input View","Flash3D",title,"Ground Truth"]):
        pen.text((margin+531*c+256,page.height-40),word,font=fnt,fill="black",anchor="mm")
    if png:page.save(dest/(name+".png"))
    page.save(dest/(name+".jpg"),quality=95,subsampling=0)
    return rows
margin=15
if __name__=="__main__":
    cv2.setNumThreads(2)
    if sys.argv[1]=="custom":
        r=compose(sys.argv[2],json.loads(sys.argv[4]),sys.argv[3],png=True)
        dump(rep/(sys.argv[2]+".csv"),r)
    else:
        part=sys.argv[1]
        assert part in ("dev","test")
        if part=="test":
            assert (rep/"held_key_deltas.csv").exists() and (rep/"held_target_deltas.csv").exists()
        rows=[]
        for j in (2,0,1):
            for n in range(11 if part=="dev" else 1,21 if part=="dev" else 11,2):
                for method,tag in [("KHalf","K"),("KTarget","T")]:
                    name=f"{tag}{n:02}_{n+1:02}_v{j+1}"
                    rows.extend(compose(name,[(n,j,None),(n+1,j,None)],method))
        assert len(rows)==60
        dump(rep/("album_"+part+".csv"),rows)
        for method in ["K","T"]:
            tile=Image.new("RGB",(1110,5*393),"white")
            for r,n in enumerate(range(1 if part=="test" else 11,11 if part=="test" else 21,2)):
                im=Image.open(dest/f"{method}{n:02}_{n+1:02}_v3.jpg")
                tile.paste(im.resize((1110,393),Image.Resampling.LANCZOS),(0,393*r))
            tile.save(rep/(method+"_"+part+".jpg"),quality=91,subsampling=0)
