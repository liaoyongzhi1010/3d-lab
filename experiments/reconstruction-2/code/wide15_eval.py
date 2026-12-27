"""Offline evaluation on three predeclared development trajectories. No updates."""
from wide15 import paths, ROOT, GROUPS, pool, root
from region500_metrics import read, tensor, cuts, avg, dump, load
from region500_panels import canvas, image, RED, TEAL
from skimage.metrics import structural_similarity
from PIL import Image
import torch, lpips, json
import numpy as np
import prepare as p

OUT = ROOT/"reports"
OUT.mkdir(parents=True,exist_ok=True)
LABELS = ["窗框与书架","开放式厨房","客厅门洞"]


def references():
    keys = {k for k,_,_ in pool}
    scenes = {e["key"]:e for e in torch.load(p.data/"test2.torch",weights_only=True,map_location="cpu")
              if e["key"] in keys}
    for n in range(len(pool)):
        k,b,d,a,gen,held = paths(n)
        e = scenes[k]
        assert np.array_equal(e["timestamps"][:gen[-1]+1].numpy(),a["timestamps"])
        assert p.frame(e,0).tobytes() == image(b/"source.png").tobytes()
        ref = p.data/"evaluation"/"wide15-v1"/k
        ref.mkdir(exist_ok=True,parents=True)
        for i in gen[1:]+held:
            f = ref/f"{i:02}.png"
            if f.exists():
                assert p.frame(e,i).tobytes() == image(f).tobytes()
            else:
                p.frame(e,i).save(f)


def regions(d,i):
    masks = {"full":np.ones((320,512),bool)}
    if i:
        with np.load(d/f"{i:02}.npz") as z:
            masks.update({name:z[name] for name in ["visible","new","edge"]})
        assert np.all(sum(masks[g].astype(int) for g in ["visible","new","edge"])==1)
    return masks


@torch.no_grad()
def score():
    torch.set_num_threads(3)
    net = lpips.LPIPS(net="alex",version="0.1",verbose=False).cpu().eval()
    spatial = lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).cpu().eval()
    rows,cost,diag = [],[],[]
    for n in range(len(pool)):
        k,b,d,a,gen,held = paths(n)
        ref = p.data/"evaluation"/"wide15-v1"/k
        folders = {"A":b/"A", **{g:d/g for g in GROUPS}}
        for g,f in [("video",b/"video/complete.json")]+[(g,d/g/"stats.json") for g in GROUPS]:
            s = json.loads(f.read_text())
            cost.append(dict(scene=k,group=g,seconds=s["seconds"],peak_MiB=s["peak_alloc_MiB"]))
            if g!="video":
                sequence = [r["frame"] for r in load(d/g/"trace.csv")]
                assert sequence == [r["frame"] for r in load(d/"S"/"trace.csv")] and len(sequence)==120
        for i in gen[1:]:
            f = f"{i:02}.png"
            gt = read(ref/f).astype(float)
            x,y = (np.abs(read(folder/f)-gt).mean(2) for folder in (b/"A",b/"video"))
            for reg,m in regions(d,i).items():
                if m.sum()>=100:
                    diag.append(dict(scene=k,frame=i,region=reg,pixels=int(m.sum()),flash=x[m].mean(),
                                     video=y[m].mean(),advantage=(x[m]-y[m]).mean()))
        for i in [0]+held:
            f = f"{i:02}.png"
            gt = read(ref/f if i else b/"source.png")
            rot = float(np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1))))
            for g,folder in folders.items():
                im = read(folder/f)
                x,y = tensor(im),tensor(gt)
                dist = net(x,y).item()
                mp = spatial(x,y)[0,0].numpy() if i else None
                s,ss = structural_similarity(gt,im,channel_axis=-1,data_range=255,
                        gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                for reg,mask in regions(d,i).items():
                    if not mask.any():
                        continue
                    mse = ((im[mask].astype(float)-gt[mask])**2).mean()
                    rows.append(dict(scene=k,view="held" if i else "source",frame=i,rotation=rot,
                        region=reg,group=g,pixels=int(mask.sum()),psnr=float(10*np.log10(255**2/mse)),
                        ssim=float(s if reg=="full" else ss[mask].mean()),
                        lpips=float(dist if reg=="full" else mp[mask].mean())))
        print(k,"scored",flush=True)
    means = [dict(**key,views=len(rs),**avg(rs)) for key,rs in cuts(rows,["scene","view","region","group"])]
    macro = [dict(**key,scenes=len(rs),views=sum(r["views"] for r in rs),**avg(rs))
             for key,rs in cuts(means,["view","region","group"])]
    cmp = [dict(**key,views=len(rs),**{g:float(np.mean([r[g] for r in rs])) for g in ["flash","video","advantage"]})
           for key,rs in cuts(diag,["scene","region"])]
    assert all(x["scenes"]==3 and x["views"]==9 for x in macro if x["view"]=="held" and x["region"]=="full")
    for key,items in [("views",rows),("scenes",means),("macro",macro),("cost",cost),
                      ("trajectory",diag),("trajectory_means",cmp)]:
        dump(OUT/(key+".csv"),items)


def panel(endpoint):
    cols = ["Flash3D","视频生成" if endpoint else "仅首帧","初始渲染约束","整帧视频","新显露区视频","保守更新","同机位实拍"]
    page,draw,text = canvas(1864,1384)
    text(16,16,"约 15° 开发场景    "+("生成轨迹终点" if endpoint else "真实留出机位"),30)
    text(1130,20,"120 步    红框按几何掩码确定，下方为局部放大",23)
    for j,label in enumerate(cols):
        text(16+263*j,72,label,23)
    for n in range(len(pool)):
        k,b,d,a,gen,held = paths(n)
        i = gen[-1] if endpoint else held[-1]
        ref = p.data/"evaluation"/"wide15-v1"/k
        name = f"{i:02}.png"
        m = regions(d,i)["new"]
        yy,xx = np.mgrid[0:201:8,0:353:8]
        # Select one diagnostic crop solely by projected support.
        z = np.pad(m.astype(float).cumsum(0).cumsum(1),((1,0),(1,0)))
        count = z[yy+120,xx+160]-z[yy,xx+160]-z[yy+120,xx]+z[yy,xx]
        pick = int(count.argmax())
        x,y = int(xx.ravel()[pick]),int(yy.ravel()[pick])
        top = 118+420*n
        text(16,top,LABELS[n]+f"    第 {i} 帧    新显露区占比 {m.mean():.1%}",21,TEAL)
        folders = [b/"A",b/"video" if endpoint else d/"S",d/"T",d/"B",d/"M",d/"W",ref]
        for j,folder in enumerate(folders):
            im = image(folder/name)
            left = 16+263*j
            page.paste(im.resize((252,158),Image.Resampling.LANCZOS),(left,top+35))
            draw.rectangle((left+round(x*252/512),top+35+round(y*158/320),
                            left+round((x+160)*252/512)-1,top+35+round((y+120)*158/320)-1),
                           outline=RED,width=2)
            page.paste(im.crop((x,y,x+160,y+120)).resize((252,189),Image.Resampling.LANCZOS),(left,top+202))
            draw.rectangle((left,top+202,left+251,top+390),outline=RED,width=2)
    page.save(OUT/("endpoint.jpg" if endpoint else "held.jpg"),quality=94,subsampling=0)


if __name__=="__main__":
    references()
    score()
    panel(False)
    panel(True)
