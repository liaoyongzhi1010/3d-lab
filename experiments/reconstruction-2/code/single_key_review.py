"""Post-fit analysis for the key-view comparison. No mutation of primary outputs."""
import json,sys
import numpy as np
import cv2
from PIL import Image
from single_score import prepare_eval, ev, dump, rep, fit, load, summarize
from single_key import spec, variants
from region500_metrics import cuts
import single_figures as fg
from single_figures import Image, RED, TEAL, shots, canvas, cam, save, names, idx, paths, regions
import final_tracks as ft

def compare(n,j):
    k,b,d,a,gen,held=paths(n)
    page,pen,text=canvas(1800,1065)
    text(14,12,f"{j:02}   {names[n][3]}     真实留出机位",27,TEAL)
    cols=["A","B","D","KBase","KHalf","GT"]
    for c,name in enumerate(["Flash3D","视频等权","固定数量门控","仅加几何","关键帧初始化","同机位实拍"]):
        text(13+298*c,60,name,24,TEAL if c==4 else "#173550")
    for r,i in enumerate(held):
        angle,pct,(x,y)=cam(n,i)
        t=103+r*320
        text(13,t,f"第 {i} 帧    转角 {angle:.1f}°    新显露内部 {pct:.1%}",18,TEAL)
        for c,g in enumerate(cols):
            im=shots(n,i,g)
            l=13+298*c
            page.paste(im.resize((280,175),Image.Resampling.LANCZOS),(l,t+33))
            pen.rectangle((l+x*280/512,t+33+y*175/320,l+(x+159)*280/512,t+33+(y+119)*175/320),outline=RED,width=2)
            page.paste(im.crop((x,y,x+160,y+120)).resize((128,96),Image.Resampling.LANCZOS),(l+76,t+215))
            pen.rectangle((l+76,t+215,l+203,t+310),outline=RED,width=2)
    save(page,f"key{j:02}")

def edges():
    rows=[]
    ft.f.active=lambda:idx
    cv2.setNumThreads(1)
    for n,k,j,e in ft.f.entries():
        _,b,d,a,gen,held=paths(n)
        assert j==gen[-1] and j not in held
        for i in held+[j]:
            inside=cv2.erode(np.uint8(regions(d,i)["new"]),np.ones((5,5),np.uint8)).astype(bool)
            frames={g:shots(n,i,g) for g in ["A","B","C","D","Prior"]+variants}
            gt=ft.f.p.frame(e,i) if i==j else shots(n,i,"GT")
            if i==j:
                frames["PC"]=shots(n,i,"PC")
                titles=["Input View","Flash3D","ViewCrafter","D","K","Ground Truth"]
                panel,pen,text=canvas(1570,745)
                for m,g in enumerate(["src","A","PC","D","KHalf","GT"]):
                    x,y=12+(m%3)*518,10+(m//3)*365
                    pic=gt if g=="GT" else shots(n,i,"src") if g=="src" else frames[g]
                    text(x,y,titles[m],26,TEAL)
                    panel.paste(pic.resize((502,314),Image.Resampling.LANCZOS),(x,y+42))
                save(panel,f"terminal{idx.index(n)+1:02}")
            def edge(im):return cv2.Canny(np.asarray(im.convert("L")),40,90,L2gradient=True).astype(bool)&inside
            def near(arr):return cv2.distanceTransform(np.uint8(~arr),cv2.DIST_L2,5)<=2
            truth=edge(gt)
            if i==j:available=truth&near(edge(frames["PC"]))&~near(edge(frames["A"]))
            for g,frame in frames.items():
                pred=edge(frame)
                hit=near(pred)
                rec=(truth&hit).sum()/max(1,truth.sum())
                pr=(pred&near(truth)).sum()/max(1,pred.sum())
                row=dict(scene=k,frame=i,view="endpoint" if i==j else "held",group=g,gt_px=truth.sum(),pred_px=pred.sum(),
                         precision=pr,recall=rec,f1=2*pr*rec/max(1.e-12,pr+rec),available="",retained="",fraction="")
                if i==j:
                    count=available.sum()
                    matches=(available&hit).sum()
                    row.update(available=count,retained=matches,fraction=matches/count if count else "")
                rows.append(row)
    def mean(rs):return {k:np.mean([r[k] for r in rs]) for k in ("precision","recall","f1")}
    scenes=[dict(**key,**mean(rs)) for key,rs in cuts(rows,["scene","view","group"])]
    macro=[]
    for key,rs in cuts(scenes,["view","group"]):
        if len(rs)!=10:continue
        fracs=[r["fraction"] for r in rows if r["view"]==key["view"] and r["group"]==key["group"] and r["fraction"]!=""]
        macro.append(dict(**key,scenes=len(rs),**mean(rs),with_detail=len(fracs),fraction=np.mean(fracs) if fracs else ""))
    dump(rep/"key_edges_views.csv",rows)
    dump(rep/"key_edges_scenes.csv",scenes)
    dump(rep/"key_edges_macro.csv",macro)

if __name__=="__main__":
    fg.level="60"
    lock=json.loads((rep/"key_lock.json").read_text())
    assert lock["spec"]==spec() and lock["main"]=="KHalf"
    tags=[g+"_60" for g in variants]
    costs=prepare_eval(True,idx,tags)
    for j,n in enumerate(idx,1):
        k,b,d,a,gen,held=fit.paths(n,True)
        place=json.loads((fit.folder(b)/"key.json").read_text())
        for g in tags:
            st=json.loads((fit.folder(b)/g/"stats.json").read_text())
            assert st["key_sha"]==place["sha"]==spec()["sha"]
            assert st["added"]==place["added"] and st["count"]==442368+place["added"]
        costs.append(dict(scene=k,group="key",seconds=place["seconds"],peak_MiB=place["peak_alloc_MiB"],
                    shared_setup="",count=place["added"],sha=place["sha"],video_hash=""))
        compare(n,j)
    dump(rep/"key_cost.csv",costs)
    tag="held_key"
    ev.score(tag,["A","B_60","C_60","D_60","Prior_60"]+tags)
    previous=load(rep/"held_test_scenes.csv")
    for row in load(rep/(tag+"_scenes.csv")):
        if row["group"] not in tags:assert row in previous
    summarize(tag,lock["main"]+"_60")
    edges()
    print("Matched main and key tables verified.")
