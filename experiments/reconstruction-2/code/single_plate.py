"""Full-frame four-column plates. Neither candidate scoring nor fitting imports this file."""
import sys,json,hashlib
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import single_fit as fit
from region500_metrics import dump
from extend_report import box
from facade_data import tracks
rep=fit.root/"results/single15/reports"
def group_dir(b,g):
    if g=="A":return b/"A"
    return fit.folder(b)/(g+"_60")

def panel(name,records,initial="A",label="Ours",keep_png=True):
    assert name.isidentifier()
    width,height,margin,gap=512,320,15,19
    page=Image.new("RGB",(4*width+3*gap+2*margin,len(records)*(height+gap)-gap+margin+82),"white")
    draw=ImageDraw.Draw(page)
    rows=[]
    for r,(test,n,j,g,rect) in enumerate(records):
        if test:
            from final_tracks import test as labels
            keys=list(map(int,(rep/"chosen.txt").read_text().split()))
            n=keys[n-1]
        else:labels=tracks
        k,b,d,a,gen,held=fit.paths(n,test)
        i=held[j]
        assert i not in gen and i!=0
        gt=fit.root/"data/evaluation"/("single15" if test else "facade15")/k/f"{i:02}.png"
        if rect is None:
            new=np.load(d/f"{i:02}.npz")["new"]
            x,y=box(new)
            rect=(x,y,x+159,y+119)
        paths=[b/"source.png",group_dir(b,initial)/f"{i:02}.png",group_dir(b,g)/f"{i:02}.png",gt]
        digests=[]
        for c,path in enumerate(paths):
            im=Image.open(path).convert("RGB")
            assert im.size==(width,height)
            digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
            l=margin+(width+gap)*c
            t=margin+(height+gap)*r
            page.paste(im,(l,t))
            draw.rectangle((l-1,t-1,l+width,t+height),outline="black",width=2)
            if c in (1,2):
                x1,y1,x2,y2=rect
                assert 0<=x1<x2<width and 0<=y1<y2<height
                draw.rectangle((l+x1-2,t+y1-2,l+x2+2,t+y2+2),
                               outline="#f00000" if c==1 else "#40d100",width=5)
        angle=np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1)))
        rows.append(dict(split="test" if test else "development",scene=k,label=labels[n][3],
            frame=i,rotation_deg=angle,method=g,initial=initial,xyxy=rect,
            source_sha=digests[0],initial_sha=digests[1],ours_sha=digests[2],gt_sha=digests[3]))
    font=ImageFont.truetype(str(fit.root/"envs/flash/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSerif-Bold.ttf"),39)
    for c,word in enumerate(["Input View","Flash3D" if initial=="A" else initial,label,"Ground Truth"]):
        draw.text((margin+(width+gap)*c+width/2,page.height-40),word,font=font,fill="black",anchor="mm")
    if keep_png:page.save(rep/(name+".png"))
    page.resize((1536,round(page.height*1536/page.width)),Image.Resampling.LANCZOS).save(rep/(name+".jpg"),quality=95,subsampling=0)
    dump(rep/(name+".csv"),rows)

if __name__=="__main__":
    which=sys.argv[1]
    if which=="dev":
        panel("door",[(False,4,-1,"KHalf",(410,0,511,319)),(False,8,-1,"KHalf",(0,0,88,319))])
    elif which=="custom":
        rec=json.loads(sys.argv[3])
        panel(sys.argv[2],rec)
    elif which=="all":
        for i in range(1,11,2):panel(f"pair{i:02}",[(True,j,-1,sys.argv[2],None) for j in (i,i+1)],keep_png=False)
