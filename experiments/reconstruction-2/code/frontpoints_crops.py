"""Add follow-up dev run separately from the first four tracks."""
from frontpoints_eval import out,load,label,Image,ImageDraw,json,csv,np,p,titles
from frontpoints_color import tracks,files
titles["open"]="开放式厨房"
def final():
    canvas=Image.new("RGB",(1494,1443),"#f5f8fc")
    draw=ImageDraw.Draw(canvas)
    label(draw,20,18,"新显露区核验    /    粗渲染、点云条件与偏色检查",29)
    for j,s in enumerate(["Flash3D","粗渲染条件生成","点云条件生成","点云生成校色后","同机位实拍"]):
        label(draw,20+j*294,76,s,20)
    order=["open","hard","kitchen","hall","sofa"]
    for i,c in enumerate(order):
        ver,k=tracks[c]
        b,d,a,n,rgb=files(c)
        meta=json.loads((out/(c+".json")).read_text())
        x1,y1,x2,y2=meta["boxes"][0]
        w,h=x2+1-x1,y2+1-y1
        x1=max(0,min(512-180,(x1+x2)//2-90))
        y1=max(0,min(320-140,(y1+y2)//2-70))
        ref=p.root/"data/evaluation"
        if c in ["open","hard"]:ref=ref/ver
        z=np.load(out/"color"/(c+".npz"))
        images=[load(b/"A"/rgb),z["original"],z["points"],z["points_corrected"],load(ref/k/rgb)]
        y=118+i*260
        for j,img in enumerate(images):
            panel=Image.fromarray(img[y1:y1+140,x1:x1+180]).resize((278,216),Image.Resampling.BICUBIC)
            x=20+j*294
            canvas.paste(panel,(x,y))
            draw.rectangle((x,y,x+277,y+215),outline="#ea4654",width=2)
        label(draw,20,y+224,titles[c]+f"    {meta['endpoint'][0]['rotation']:.2f}°",18)
    canvas.save(out/"crops.jpg",quality=96)
    open_meta=json.loads((out/"open.json").read_text())
    print("open condition / baseline / points:",[round(open_meta[s]["seconds"],2) for s in ["condition","baseline","points"]])
    print("open means:")
    with (out/"open.csv").open() as f: rows=list(csv.DictReader(f))
    for region in ("new","visible"):
        group=[r for r in rows if r["region"]==region and int(r["pixels"])>=100]
        print(region,len(group),[np.mean([float(r[method]) for r in group]) for method in ("flash","original","points")])
if __name__=="__main__":final()
