"""Evaluation only. Validation cameras and held cameras are distinct."""
from structure_fit import paths,R,root
from wide15_eval import regions,LABELS
from region500_metrics import read,tensor,dump,avg,cuts,load
from region500_panels import canvas,image,RED,TEAL
from skimage.metrics import structural_similarity
from PIL import Image
import numpy as np
import torch,lpips,sys,json
OUT=R/"reports"
OUT.mkdir(exist_ok=True,parents=True)


def folder(n,g):
    k,b,d,a,gen,held=paths(n)
    if g=="A":return b/"A"
    if g=="V":return b/"video"
    if g=="GT":return root/"data/evaluation/wide15-v1"/k
    return R/k/g


@torch.no_grad()
def evaluate(tag,groups):
    torch.set_num_threads(3)
    final=tag.startswith("held")
    dev="cuda" if torch.cuda.is_available() else "cpu"
    net=lpips.LPIPS(net="alex",version="0.1",verbose=False).to(dev).eval()
    spatial=lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).to(dev).eval()
    rows=[]
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        indices=[0]+(held if final else gen[-6:])
        for i in indices:
            f=f"{i:02}.png"
            gt=read(folder(n,"GT")/f if i else b/"source.png")
            masks=regions(d,i)
            for g in groups:
                if g=="V" and not i: continue
                im=read(folder(n,g)/f)
                x,y=tensor(im).to(dev),tensor(gt).to(dev)
                dist=net(x,y).item()
                mp=spatial(x,y)[0,0].cpu().numpy() if i else None
                s,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,
                    gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                for reg,m in masks.items():
                    if not m.any(): continue
                    mse=np.square(im[m].astype(float)-gt[m]).mean()
                    rows.append(dict(scene=k,view=("held" if final else "late") if i else "source",
                        frame=i,region=reg,group=g,pixels=int(m.sum()),psnr=float(10*np.log10(255**2/mse)),
                        ssim=float(s if reg=="full" else ss[m].mean()),
                        lpips=float(dist if reg=="full" else mp[m].mean())))
        print(n,"scored",flush=True)
    means=[dict(**key,views=len(rs),**avg(rs)) for key,rs in cuts(rows,["scene","view","region","group"])]
    macro=[dict(**key,scenes=len(rs),views=sum(r["views"] for r in rs),**avg(rs))
           for key,rs in cuts(means,["view","region","group"])]
    if final:
        for m in means:
            if m["group"] not in ("A","B"):continue
            base=load(root/"results/wide15-v1/reports/scenes.csv")
            old=next(r for r in base if all(r[c]==m[c] for c in ["scene","view","region","group"]))
            assert max(abs(m[c]-float(old[c])) for c in ["psnr","ssim","lpips"])<2e-5
    for suffix,data in [("views",rows),("scenes",means),("macro",macro)]:
        dump(OUT/(tag+"_"+suffix+".csv"),data)
    for r in macro:
        if r["view"]!="source" and r["region"] in ["full","new","visible"]:
            print(r["group"],r["region"],*[round(r[c],5) for c in ("psnr","ssim","lpips")])


def panel(tag,groups):
    final=tag.startswith("held")
    groups=groups+["GT"]
    w=256
    titles={"A":"Flash3D","V":"生成视频","GT":"同机位实拍","B":"视频等权",
            "Q":"分频融合","R":"校正亮度","T1":"前景细节","T2":"加强结构损失","U":"前景深度校正","N":"保留高频","X":"局部偏差核对","Y":"全区深度校正","D":"局部均值约束","E":"降低远处权重","P":"减弱填充层","L":"分频补全","K":"只做分频","F":"保留视频细节","C":"限制色偏","J":"视频增密","G":"细节＋增密"}
    page,draw,text=canvas(len(groups)*(w+10)+20,1356)
    text(15,15,"约 15° 三景    "+("真实留出机位" if final else "视频轨迹终点"),30)
    text(670,20,"红框由原几何掩码确定，下方为同一位置放大",21)
    for j,g in enumerate(groups):
        text(15+j*(w+10),70,titles.get(g,g),22)
    for n in range(3):
        k,b,d,a,gen,held=paths(n)
        i=held[-1] if final else gen[-1]
        m=regions(d,i)["new"]
        yy,xx=np.mgrid[:201:8,:353:8]
        z=np.pad(m.astype(float).cumsum(0).cumsum(1),((1,0),(1,0)))
        count=z[yy+120,xx+160]-z[yy,xx+160]-z[yy+120,xx]+z[yy,xx]
        pick=int(count.argmax())
        x,y=int(xx.ravel()[pick]),int(yy.ravel()[pick])
        top=111+413*n
        text(15,top,LABELS[n]+f"    第 {i} 帧     新显露区 {m.mean():.1%}",20,TEAL)
        for j,g in enumerate(groups):
            im=image(folder(n,g)/f"{i:02}.png")
            left=15+j*(w+10)
            page.paste(im.resize((w,160),Image.Resampling.LANCZOS),(left,top+31))
            draw.rectangle((left+x//2,top+31+y//2,left+(x+160)//2-1,top+30+(y+120)//2),outline=RED,width=2)
            page.paste(im.crop((x,y,x+160,y+120)).resize((w,192),Image.Resampling.LANCZOS),(left,top+198))
            draw.rectangle((left,top+198,left+w-1,top+389),outline=RED,width=2)
    page.save(OUT/(tag+".jpg"),quality=90,subsampling=0)
    page.resize((page.width*2//3,904),Image.Resampling.LANCZOS).save(OUT/(tag+"_small.jpg"),quality=85)


if __name__=="__main__":
    tag=sys.argv[2]
    groups=sys.argv[3:]
    if sys.argv[1]=="panel":panel(tag,groups)
    else:evaluate(tag,groups)
