"""Inspect the exact same geometry-defined crops for all methods, cameras and scenes."""
from facade_eval import *
from facade_fit import plan
def make_sheet(tag,chosen,indices,overview=False):
    cams=[-1] if overview else [0,1,2]
    step=524 if overview else 309
    height=670 if overview else 272
    board,pen,text=canvas(4*step+22,112+height*len(indices)*len(cams))
    text(15,14,"真实留出机位    新显露区域对比",28,TEAL)
    for col,label in enumerate(("Flash3D","单视频等权","本轮优化","同机位实拍")):
        text(16+step*col,66,label,24,TEAL if col==2 else "#15304a")
    pos=0
    for n in indices:
        k,b,d,a,gen,held=paths(n)
        for j in cams:
            i=held[j]
            m=regions(d,i)["new"]
            x,y=box(m)
            rot=np.degrees(np.arccos(np.clip((a["T"][i,:3,:3].trace()-1)/2,-1,1)))
            top=112+height*pos
            text(16,top,tracks[n][-1]+f"    第 {i} 帧    {rot:.1f}°    新显露区 {m.mean():.1%}",22,TEAL)
            for col,g in enumerate(("A","B",chosen,"GT")):
                im=image(path(n,g,i))
                left=16+col*step
                t=top+34
                if overview:
                    board.paste(im,(left,t))
                    pen.rectangle((left+x,t+y,left+x+159,t+y+119),outline=RED,width=3)
                    t+=329
                    left+=70
                w=372 if overview else 296
                h=w*3//4
                board.paste(im.crop((x,y,x+160,y+120)).resize((w,h),Image.Resampling.LANCZOS),(left,t))
                pen.rectangle((left,t,left+w-1,t+h-1),outline=RED,width=2)
            pos+=1
    board.save(reports/(tag+".jpg"),quality=93,subsampling=0)
def final(chosen):
    main=[0,1]+list(map(int,(reports/"selected.txt").read_text().split()))
    s=load(reports/"held_scenes.csv")
    assert indices==main+[2]
    pairs=[]
    for part,ids in [("all",main),("initial",[0,1]),("extra",main[2:])]:
        for reg in ["full","visible","edge","new"]:
            for ref in ["A","B"]:
                for metric in ("psnr","ssim","lpips"):
                    vals=[]
                    for n in ids:
                        k=tracks[n][0]
                        data={r["group"]:float(r[metric]) for r in s if r["view"]=="held" and r["scene"]==k and r["region"]==reg and int(r["views"])==3}
                        vals.append(data[chosen]-data[ref])
                    pairs.append(dict(part=part,ref=ref,region=reg,metric=metric,delta=float(np.mean(vals)),wins=sum(x<0 if metric=="lpips" else x>0 for x in vals),scenes=len(vals)))
        selected=[r for r in s if r["scene"] in {tracks[n][0] for n in ids}]
        macro=[dict(**key,scenes=len(rs),views=sum(int(t["views"]) for t in rs),**avg(rs))
               for key,rs in cuts(selected,["view","region","group"])]
        dump(reports/(part+"_macro.csv"),macro)
    more=load(reports/"held_controls_scenes.csv")
    for row in more:
        if row["group"] in ["A","B",chosen]:
            orig=next(r for r in s if all(r[f]==row[f] for f in ("scene","view","region","group")))
            assert max(abs(float(orig[f])-float(row[f])) for f in ("psnr","ssim","lpips"))<1e-4
    dump(reports/"pairs.csv",pairs)
    costs=[]
    for n in indices:
        k,b,d,a,gen,held=paths(n)
        for g,file in [("A",b/"A.json"),("video",b/"video/complete.json")]+[(g,d/g/"stats.json") for g in ("B",chosen)]:
            row=json.loads(file.read_text())
            if g in ["B",chosen]:assert [int(r["frame"]) for r in load(d/g/"trace.csv")]==plan(n)
            costs.append(dict(scene=k,group=g,steps=row.get("steps",0),seconds=row["seconds"],peak_MiB=row["peak_alloc_MiB"],
                              added=row.get("added",0),sha=row.get("sha",row.get("sha256_inputs",""))))
        if n!=2:
            from extend_fit import validate
            validate(b,a,gen)
            other=b.parent.with_name("facade15-frontpoints-v1")/k
            for g,file in [("points",other/"A.json"),("pc_video",other/"video/complete.json")]+[(g,d/g/"stats.json") for g in ("Duo","Ponly")]:
                st=json.loads(file.read_text())
                costs.append(dict(scene=k,group=g,steps=st.get("steps",0),seconds=st["seconds"],peak_MiB=st["peak_alloc_MiB"],added=st.get("added",0),sha=st.get("sha",st.get("sha256_inputs",""))))
        if n!=2:make_sheet("views"+str(n),chosen,[n])
    dump(reports/"cost.csv",costs)
    make_sheet("overview",chosen,main,True)
    make_sheet("extra_full",chosen,main[2:],True)
if __name__=="__main__": final(sys.argv[1])
