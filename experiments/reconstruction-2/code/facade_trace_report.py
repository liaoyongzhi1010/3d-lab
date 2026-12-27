"""Exploratory comparison only. The earlier seven-scene result stays frozen."""
from facade_review import *
from facade_feature import pick
from facade_fit import rgb,target,cv2
from PIL import ImageDraw

def diag():
    rows=[]
    parts=[4,3,5,0,1]
    labels=["点云条件视频","原监督目标","原优化渲染","新监督目标","新优化渲染","同机位实拍"]
    page,pen,text=canvas(6*241+10,len(parts)*225+52)
    for j,label in enumerate(labels):text(12+j*241,10,label,20,TEAL)
    for r,n in enumerate(parts):
        k,b,d,a,gen,held=paths(n)
        i=gen[-1]
        x,y=pick(n,i)
        m=regions(d,i)["new"]
        top=49+r*225
        text(12,top,tracks[n][-1]+f"    生成轨迹终点 {i}    红框内新显露像素的平均水平梯度见 trace_strength.csv",17)
        for j,g in enumerate(["PC","LockTarget","Lock","TraceTarget","Trace","GT"]):
            if g.endswith("Target"):
                ar=target(b,d,i,g[:-6])
                im=Image.fromarray(np.uint8(ar*255+.5))
            else:im=image(path(n,g,i))
            crop=im.crop((x,y,x+160,y+120))
            l,t=12+j*241,top+30
            page.paste(crop.resize((231,173),Image.Resampling.LANCZOS),(l,t))
            pen.rectangle((l,t,l+230,t+172),outline=RED,width=2)
            inside=m[y:y+120,x:x+160]
            dx=np.abs(np.diff(np.asarray(crop.convert("L"),dtype=float),axis=1))
            vals=dx[inside[:,:-1]&inside[:,1:]]
            rows.append(dict(scene=k,group=g,index=i,x=x,y=y,abs_dx=np.mean(vals),p99_dx=np.percentile(vals,99)))
    dump(reports/"trace_strength.csv",rows)
    page.save(reports/"trace_diag.jpg",quality=91)
def results():
    rows=[]
    for n in indices:
        k,b,d,a,gen,held=paths(n)
        for group in ("Trace","Anchor"):
            assert [int(x["frame"]) for x in load(d/group/"trace.csv")]==plan(n)
            rows.append(json.loads((d/group/"stats.json").read_text()))
    dump(reports/"trace_cost.csv",rows)
    data=load(reports/"held_trace_scenes.csv")
    for name,part in [("five",indices[:5]),("two",indices[5:])]:
        subset=[r for r in data if r["scene"] in [tracks[n][0] for n in part]]
        means=[dict(**key,scenes=len(rs),views=sum(int(r["views"]) for r in rs),**avg(rs))
               for key,rs in cuts(subset,["view","region","group"])]
        dump(reports/("trace_"+name+".csv"),means)
if __name__=="__main__":
    if sys.argv[1]=="diag":diag()
    else:
        assert indices==[0,1,3,4,5,7,8]
        results()
