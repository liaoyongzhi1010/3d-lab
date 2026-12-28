"""Additional offline diagnostics. Run only after held-out scoring has finished."""
import itertools, sys, json, hashlib
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import single_figures as fig
from single_figures import rep, root, idx, paths, names, shots, canvas, RED, TEAL, save, cam, regions, dump, load
from region500_metrics import cuts
import final_tracks as ft

def robustness():
    out=[]
    paired=load(rep/"held_test_deltas.csv")
    for key,rows in cuts(paired,["view","region","reference","metric"]):
        assert len(rows)==len(set(r["scene"] for r in rows))==10
        x=np.array([float(r["delta"]) for r in rows])
        loo=(x.sum()-x)/(len(x)-1)
        flips=np.array(list(itertools.product([1,-1],repeat=len(x))))
        p=np.mean(np.abs(flips@x)>=abs(x.sum())-1.e-10)
        out.append(dict(**key,median=np.median(x),loo_min=loo.min(),loo_max=loo.max(),
            p_signflip=p,p_holm_9="",ties=int(np.count_nonzero(x==0))))
    chosen=[r for r in out if r["view"]=="held" and r["region"]=="new" and r["reference"].split("_")[0] in ("A","B","C")]
    assert len(chosen)==9
    a=0.
    for j,r in enumerate(sorted(chosen,key=lambda r:r["p_signflip"])):
        a=max(a,min(1.,r["p_signflip"]*(len(chosen)-j)))
        r["p_holm_9"]=a
    dump(rep/"robustness.csv",out)

def check():
    import datetime
    locked=json.loads((rep/"lock.json").read_text())
    for file,digest in locked["sha256"].items():
        f=(Path(__file__).parent if file.endswith(".py") else rep)/file
        assert digest==hashlib.sha256(f.read_bytes()).hexdigest()
    assert idx==locked["indices"] and fig.level==locked["level"]
    rows=[]
    for n in idx:
        k,b,d,a,gen,held=paths(n)
        pc=fig.pcdir(b)
        info=json.loads((pc/"A.json").read_text())
        v=json.loads((pc/"video/complete.json").read_text())
        err=max(t["max_projection_error_px"] for t in info["frames"])
        assert err<.015 and len(info["frames"])==len(gen)
        meta=json.loads((b/"single/maps/info.json").read_text())
        assert meta["video_hash"]==hashlib.sha256(b"".join((pc/"video"/f"{i:02}.png").read_bytes() for i in gen[1:])).hexdigest()
        weights=[]
        for i in gen[1:]:
            with np.load(b/"single/maps"/f"{i:02}.npz") as m:
                masks=regions(d,i)
                for reg,t,limit in [("visible","src",.08),("new","nei",float(fig.level)/100.)]:
                    valid=masks[reg]
                    if not valid.any():continue
                    vals=limit*m[t][valid]
                    weights.append((reg,len(vals),float(vals.sum()),int((vals>=.25).sum())))
        row=dict(scene=k,source_mae_255=info["source_mae_before_restore"],max_projection_px=err,
            seed=v["seed"],count=len(gen)-1,video_hash=meta["video_hash"])
        for reg in ("visible","new"):
            _,count,total,quarter=zip(*(t for t in weights if t[0]==reg))
            row[reg+"_mean"]=sum(total)/sum(count)
            row[reg+"_ge25"]=sum(quarter)/sum(count)
        rows.append(row)
    dump(rep/"input_audit.csv",rows)

def endpoint(n,j,i,frames):
    page,pen,txt=canvas(1680,670)
    angle,pct,(x,y)=cam(n,i)
    txt(16,15,f"{j:02}  {names[n][3]}    生成轨迹终点    第 {i} 帧    转角 {angle:.1f}°    新显露内部 {pct:.1%}",28,TEAL)
    for m,(g,label) in enumerate(zip(["A","PC","B","D","GT"],["Flash3D","生成视频","视频等权","区域门控","同机位实拍"])):
        l=16+m*332
        txt(l,72,label,28,TEAL if g=="D" else "#173550")
        im=frames[g]
        page.paste(im.resize((316,198),Image.Resampling.LANCZOS),(l,122))
        pen.rectangle((l+x*316/512,122+y*198/320,l+(x+159)*316/512,122+(y+119)*198/320),outline=RED,width=3)
        page.paste(im.crop((x,y,x+160,y+120)).resize((316,237),Image.Resampling.LANCZOS),(l,338))
        pen.rectangle((l,338,l+315,574),outline=RED,width=3)
    txt(16,604,"该机位参与视频监督，实拍只供事后检查。独立留出结果见另图。",25,TEAL)
    save(page,f"end{j:02}")

def edge_eval():
    cv2.setNumThreads(1)
    ft.f.active=lambda:idx
    rows=[]
    for n,k,j,e in ft.f.entries():
        _,b,d,a,gen,held=paths(n)
        assert j==gen[-1] and j not in held
        assert np.array_equal(e["timestamps"][:j+1].numpy(),a["timestamps"])
        for i in held+[j]:
            mask=regions(d,i)["new"]
            inside=cv2.erode(np.uint8(mask),np.ones((5,5),np.uint8)).astype(bool)
            frames={g:shots(n,i,g) for g in ("A","B","C","D","Prior","Self")}
            if i==j:
                frames["PC"]=shots(n,i,"PC")
                frames["GT"]=ft.f.p.frame(e,i)
                endpoint(n,idx.index(n)+1,i,frames)
            else:frames["GT"]=shots(n,i,"GT")
            def edges(im):
                return cv2.Canny(np.asarray(im.convert("L")),40,90,L2gradient=True).astype(bool)&inside
            def near(arr):return cv2.distanceTransform(np.uint8(~arr),cv2.DIST_L2,5)<=2
            gt=edges(frames.pop("GT"))
            present=near(gt)
            for g,frame in frames.items():
                pred=edges(frame)
                fp=(pred&present).sum()
                hit=near(pred)
                rec=(gt&hit).sum()/max(1,gt.sum())
                pr=fp/max(1,pred.sum())
                row=dict(scene=k,frame=i,view="endpoint" if i==j else "held",group=g,gt_px=gt.sum(),pred_px=pred.sum(),
                         precision=pr,recall=rec,f1=2*pr*rec/max(1.e-12,pr+rec),available="",retained="")
                if i==j:
                    correct=gt&near(edges(frames["PC"]))&~near(edges(frames["A"]))
                    row.update(available=correct.sum(),retained=(correct&hit).sum())
                rows.append(row)
    assert len(rows)==250
    dump(rep/"edges_views.csv",rows)
    def mean(rs):
        return {k:np.mean([r[k] for r in rs]) for k in ("precision","recall","f1")}
    scenes=[dict(**key,**mean(rs)) for key,rs in cuts(rows,["scene","view","group"])]
    macro=[dict(**key,scenes=len(rs),**mean(rs)) for key,rs in cuts(scenes,["view","group"])]
    dump(rep/"edges_scenes.csv",scenes)
    dump(rep/"edges_macro.csv",macro)

if __name__=="__main__":
    fig.level=(rep/"level.txt").read_text().strip()
    if "check" in sys.argv:check()
    else:
        assert len(load(rep/"held_test_scenes.csv"))==550
        check()
        robustness()
        edge_eval()
