"""Supplementary comparison after the primary test, without changing its tables."""
from single_score import prepare_eval, ev, dump, rep, fit, load, summarize, json
from single_capacity import indices, arms, spec
import single_figures as fg
from single_figures import Image, RED, TEAL, shots, canvas, cam, save, names

def sheets(n,j):
    k,b,d,a,gen,held=fit.paths(n,True)
    i=held[-1]
    angle,pct,(x,y)=cam(n,i)
    page,pen,text=canvas(1660,670)
    text(16,15,f"{j:02}  {names[n][3]}    真实留出机位    第 {i} 帧    转角 {angle:.1f}°    新显露内部 {pct:.1%}",28,TEAL)
    for m,(g,label) in enumerate(zip(["A","B","D","DenseD","GT"],["Flash3D","视频等权","门控固定数量","门控一次增密","同机位实拍"])):
        l=16+m*328
        text(l,72,label,27,TEAL if g=="DenseD" else "#173550")
        im=shots(n,i,g)
        page.paste(im.resize((312,195),Image.Resampling.LANCZOS),(l,122))
        pen.rectangle((l+x*312/512,122+y*195/320,l+(x+159)*312/512,122+(y+119)*195/320),outline=RED,width=3)
        page.paste(im.crop((x,y,x+160,y+120)).resize((312,234),Image.Resampling.LANCZOS),(l,338))
        pen.rectangle((l,338,l+311,571),outline=RED,width=3)
    text(16,603,"门控两组采用相同监督目标、帧序和优化步数。只改变高斯数量及其初始化。",25,TEAL)
    save(page,f"dense{j:02}")

if __name__=="__main__":
    fg.level=(rep/"level.txt").read_text().strip()
    assert (rep/"held_test_deltas.csv").exists()
    assert json.loads((rep/"capacity_lock.json").read_text())==spec()
    extra=["Dense"+g for g in arms()]
    costs=prepare_eval(True,indices(),extra)
    for j,n in enumerate(indices(),1):
        k,b,d,a,gen,held=fit.paths(n,True)
        r=json.loads((fit.folder(b)/"placement.json").read_text())
        for g in extra:
            s=json.loads((fit.folder(b)/g/"stats.json").read_text())
            assert s["capacity_sha"]==r["sha"]==spec()["sha"]
            assert s["added"]==r["added"] and s["count"]==r["count"]
        costs.append(dict(scene=k,group="placement",seconds=r["seconds"],peak_MiB=r["peak_alloc_MiB"],
                    shared_setup="",count=r["count"],sha=r["sha"],video_hash=""))
        sheets(n,j)
    dump(rep/"capacity_cost.csv",costs)
    tag="held_capacity"
    ev.score(tag,["A"]+arms()+extra)
    compare=load(rep/"held_test_scenes.csv")
    for row in load(rep/(tag+"_scenes.csv")):
        if row["group"] not in extra:assert row in compare
    summarize(tag,extra[-1])
    print("Matched fixed-count rows verified.")
