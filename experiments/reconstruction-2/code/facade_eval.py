"""Offline only. Never import this file from training."""
from facade_data import paths,tracks,entries,name,reports,root,p
import facade_data as data
from region500_metrics import read,tensor,dump,avg,cuts,load,torch,lpips,structural_similarity
from region500_panels import image,canvas,RED,TEAL
from wide15_eval import regions
from extend_report import box
import numpy as np
from PIL import Image
import sys,json
import os
indices=list(map(int,os.environ.get("INDICES","0,1,2").split(",")))
ref=root/"data/evaluation"/name

def references(part):
    data.active=lambda:indices
    for n,k,j,e in entries():
        if n not in indices:continue
        _,b,d,a,gen,held=paths(n)
        assert np.array_equal(e["timestamps"][:j+1].numpy(),a["timestamps"])
        assert p.frame(e,0).tobytes()==image(b/"source.png").tobytes()
        folder=ref/k
        folder.mkdir(exist_ok=True,parents=True)
        for i in (held if part=="held" else gen[-6:]):
            p.frame(e,i).save(folder/f"{i:02}.png")

def path(n,g,i):
    k,b,d,a,gen,held=paths(n)
    if g=="src":return b/"source.png"
    if g=="depth":return b/"front.png"
    if g=="GT":return ref/k/f"{i:02}.png" if i else b/"source.png"
    if g=="PC":return b.parent.with_name(name+"-frontpoints-v1")/k/"video"/f"{i:02}.png"
    if g in ["A","video"]:return b/g/f"{i:02}.png"
    return d/g/f"{i:02}.png"

@torch.no_grad()
def score(tag,groups):
    torch.set_num_threads(3)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    net=lpips.LPIPS(net="alex",version="0.1",verbose=False).to(dev).eval()
    spatial=lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).to(dev).eval()
    rows=[]
    for n in indices:
        k,b,d,a,gen,held=paths(n)
        for i in [0]+(held if tag.startswith(("held","reserve_")) else gen[-6:]):
            gt=read(path(n,"GT",i))
            masks=regions(d,i)
            for g in groups:
                if g in ("video","PC") and (i==0 or i in held):continue
                im=read(path(n,g,i))
                x,y=tensor(im).to(dev),tensor(gt).to(dev)
                dist=net(x,y).item()
                mp=spatial(x,y)[0,0].cpu().numpy() if i else None
                s,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,
                    gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                for reg,m in masks.items():
                    if not m.any():continue
                    mse=np.square(im[m].astype(float)-gt[m]).mean()
                    rows.append(dict(scene=k,view=("held" if tag.startswith(("held","reserve_")) else tag) if i else "source",frame=i,region=reg,group=g,pixels=int(m.sum()),
                          psnr=float(10*np.log10(255**2/mse)),ssim=float(s if reg=="full" else ss[m].mean()),
                          lpips=float(dist if reg=="full" else mp[m].mean())))
    means=[dict(**key,views=len(rs),**avg(rs)) for key,rs in cuts(rows,["scene","view","region","group"])]
    macro=[dict(**key,scenes=len(rs),views=sum(r["views"] for r in rs),**avg(rs))
           for key,rs in cuts(means,["view","region","group"])]
    for suffix,data in [("views",rows),("scenes",means),("macro",macro)]:dump(reports/(tag+"_"+suffix+".csv"),data)
    for r in macro:
        if r["view"]==tag and r["region"] in ["full","new","visible"]:
            print(r["group"],r["region"],*[round(r[c],5) for c in ("psnr","ssim","lpips")])

def panel(tag,groups):
    thumb=tag.endswith("init")
    labels=dict(src="输入首帧",depth="首层深度",A="Flash3D",video="生成视频",PC="点云条件视频",B="视频等权",Ponly="点云视频等权",Duo="双视频等权",GT="同机位实拍")
    heldout=tag.startswith(("held","reserve_"))
    if heldout:labels[groups[-2]]="本轮优化"
    step=252 if thumb else 302
    h=211 if thumb else 276
    page,draw,text=canvas(step*len(groups)+16,h*len(indices)+50)
    for j,g in enumerate(groups):text(12+j*step,12,labels.get(g,g),21,TEAL)
    for row,n in enumerate(indices):
        k,b,d,a,gen,held=paths(n)
        i=held[-1] if heldout else gen[-1]
        m=regions(d,i)["new"]
        x,y=box(m)
        top=48+row*h
        deg=np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1)))
        text(12,top,tracks[n][-1]+("   留出机位" if heldout else "   视频轨迹终点")+f" {i}    {deg:.1f}°    新显露区 {m.mean():.1%}",18)
        for j,g in enumerate(groups):
            im=image(path(n,g,i))
            if thumb and g not in ("src","depth"):
                from PIL import ImageDraw
                ImageDraw.Draw(im).rectangle((x,y,x+159,y+119),outline=RED,width=4)
            if not thumb:im=im.crop((x,y,x+160,y+120))
            w=step-12
            hh=int(w*im.height/im.width)
            l,t=12+step*j,top+34
            page.paste(im.resize((w,hh),Image.Resampling.LANCZOS),(l,t))
            if not thumb:draw.rectangle((l,t,l+w-1,t+hh-1),outline=RED,width=2)
    page.save(reports/(tag+".jpg"),quality=91)
if __name__=="__main__":
    mode,tag,*groups=sys.argv[1:]
    if mode=="ref":references(tag)
    if mode=="score":score(tag,groups)
    if mode=="panel":panel(tag,groups)
