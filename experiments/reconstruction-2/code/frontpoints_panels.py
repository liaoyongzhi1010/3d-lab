"""Panels for paired generation and a separate source-only development roster."""
from frontpoints_eval import *
from frontpoints_dev import pool,version
def preview():
    page=Image.new("RGB",(1476,1030),"#f6f8fc")
    draw=ImageDraw.Draw(page)
    label(draw,18,15,"独立开发样本  /  按首帧和相机轨迹预选，尚未生成视频",29)
    for i,s in enumerate(["真实首帧","Flash3D 目标机位","几何新显露候选区（橙色）"]):
        label(draw,18+i*486,68,s)
    rows=[]
    for j,(k,f,note) in enumerate(pool):
        base=p.root/"results"/version/k
        a=np.load(base/"poses.npz")
        assert f==int(a["trajectory"][-1])
        _,s,e=project(read(base/"source.png"),np.load(base/"depth_layers.npy")[0],a["K"][0],a["K"][f],a["T"][f])
        A=load(base/"A"/f"{f:02}.png")
        overlay=A*.55
        overlay[~s&~e]=A[~s&~e]*.28+np.array([255,153,30])*.72
        deg=np.degrees(np.arccos(np.clip((a["T"][f,:3,:3].trace()-1)/2,-1,1)))
        y=100+j*315
        for i,img in enumerate([load(base/"source.png"),A,overlay.astype("uint8")]):
            page.paste(Image.fromarray(img).resize((466,291)),(18+486*i,y))
        text=f"{deg:.2f}°   /   {(~s&~e).mean():.2%}"
        draw.rectangle((990,y+4,1215,y+34),fill="white")
        label(draw,999,y+9,text,18)
        rows.append([k,f,round(float(deg),4),round(float((~s&~e).mean()),6),json.loads((base/"A.json").read_text())["landmarks"]])
    print(rows)
    with (out/"dev15.csv").open("w") as file:
        w=csv.writer(file,lineterminator="\n")
        w.writerow(["scene","frame","rotation","uncovered_interior_fraction","source_landmarks"])
        w.writerows(rows)
    page.save(out/"dev15.jpg",quality=94)
def summary():
    page=Image.new("RGB",(1596,1205),"#f6f8fc")
    draw=ImageDraw.Draw(page)
    label(draw,18,15,"ViewCrafter 条件对照    /    同一轨迹、首帧和种子",29)
    for i,s in enumerate(["Flash3D","粗渲染条件生成","首图点云条件生成","同机位实拍"]):
        label(draw,18+394*i,65,s,22)
    rows=[]
    for j,(case,(ver,k)) in enumerate(cases.items()):
        meta=json.loads((out/(case+".json")).read_text())
        ep=meta["endpoint"][0]
        n=ep["frame"]
        ref=p.root/"data/evaluation"
        if case=="hard":ref=ref/ver
        d=p.root/"results"/ver/k
        y=102+j*273
        for i,folder in enumerate([d/"A",d/"video",p.root/"results"/(ver+"-frontpoints-v1")/k/"video",ref/k]):
            im=Image.open(folder/f"{n:02}.png").convert("RGB")
            pen=ImageDraw.Draw(im)
            for box in meta["boxes"]:pen.rectangle(tuple(box),outline="#ff2338",width=3)
            page.paste(im.resize((378,236)),(18+394*i,y))
        label(draw,18,y+242,titles[case]+f"   {ep['rotation']:.2f}°      新显露候选区内部占 {ep['fraction']:.2%}",19)
        with (out/(case+"_metrics.csv")).open() as f:rows.extend(list(csv.DictReader(f)))
    page.save(out/"paired.jpg",quality=95)
    with (out/"endpoints.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    stats=[]
    for case in ["kitchen","hall","sofa"]:
        with (out/(case+".csv")).open() as f:results=list(csv.DictReader(f))
        for region in ("new","visible"):
            data=[r for r in results if r["region"]==region and int(r["pixels"])>=100]
            stats.append([case,region,len(data)]+[round(float(np.mean([float(r[method]) for r in data])),4) for method in ("flash","original","points")])
    with (out/"averages.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["case","region","frames_min100","flash_MAE","original_MAE","points_MAE"])
        w.writerows(stats)
    print(stats)
if __name__=="__main__": {"preview":preview,"summary":summary}[sys.argv[1]]()
