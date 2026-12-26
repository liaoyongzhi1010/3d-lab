from frontpoints_eval import out, cases, titles, label, csv, json, Image, ImageDraw
rows=list(csv.DictReader((out/"endpoints.csv").open()))
page=Image.new("RGB",(1470,855),"#f5f8fc")
d=ImageDraw.Draw(page)
label(d,30,24,"新显露候选区  /  轨迹末帧与同机位实拍的距离",32)
colors=["#486488","#d58937","#088a80"]
for j,title in enumerate(["Flash3D","粗渲染条件生成","点云条件生成"]):
    x=742+j*234
    d.rectangle((x,31,x+22,53),fill=colors[j])
    label(d,x+31,28,title,21)
label(d,300,95,"平均绝对误差  ↓",23)
label(d,902,95,"空间 LPIPS  ↓",23)
perf=[]
for i,case in enumerate(cases):
    meta=json.loads((out/(case+".json")).read_text())
    ep=meta["endpoint"][0]
    perf.append([case,ep["rotation"],ep["fraction"]]+[round(meta[stage][key],3) for stage in ["condition","baseline","points"] for key in ["seconds","peak_alloc_MiB","peak_reserved_MiB"]])
    y=153+i*149
    label(d,32,y+12,titles[case],23)
    label(d,32,y+51,f"{ep['rotation']:.2f}°    占 {ep['fraction']:.2%}",19)
    for j,method in enumerate(["flash","original","points"]):
        row=next(r for r in rows if r["region"]=="new" and r["case"]==case and r["method"]==method)
        for x,key,lim,prec in [(300,"mae",90,2),(902,"spatial_lpips",.9,3)]:
            z=float(row[key])
            y0=y+36*j
            last=x+int(z/lim*468)
            d.rectangle((x,y0,last,y0+21),fill=colors[j])
            label(d,last+12,y0,f"{z:.{prec}f}",19)
    d.line((30,y+122,1435,y+122),fill="#cad6e3")
label(d,30,763,"占比为首图前表面重投影未覆盖且排除边界后的像素比例。各组在同一掩码内计算，数值越低越好。",19)
label(d,30,800,"空间 LPIPS 以全图提取特征后在区域内平均，邻近可见区会影响分数。四条轨迹来自三个开发场景。",19)
page.save(out/"metrics.png")
with (out/"cost.csv").open("w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["case","angle","new_fraction"]+[a+"_"+k for a in ["condition","baseline","points"] for k in ["seconds","alloc_MiB","reserved_MiB"]])
    w.writerows(perf)
