"""Scientific panels rendered on the experiment host."""
from diagnose import *
from PIL import ImageDraw,ImageFont
import matplotlib as mpl
fontfile=str(R/"cache/priqa/sc.ttf")
def label(x,y,text,size=22,color="#173452",bold=False):
    font=ImageFont.truetype(fontfile,size)
    font.set_variation_by_axes([680 if bold else 440])
    draw.text((x,y),text,fill=color,font=font,anchor="lt")
def canvas(w,h):
    global page,draw
    page=Image.new("RGB",(w,h),"#f5f7fb")
    draw=ImageDraw.Draw(page)
def heat(t):
    return (mpl.colormaps["viridis"](np.clip(t,0,1))[...,:3]*255).astype("uint8")
def overlay(img,sel,color):
    dim=img*.40
    dim[sel]=.38*img[sel]+.62*np.array(color)
    return dim.astype("uint8")
maskviz=overlay(v,keep,[15,248,187])
truth=v*.35
for m,c in [(gain>0,[15,248,187]),(gain<0,[255,150,34]),(gain==0,[242,242,244])]:
    u=m&keep
    truth[u]=v[u]*.27+np.array(c)*.73
truth=truth.astype("uint8")
boxes=p["boxes_xyxy_inclusive"]
canvas(1616,892)
label(24,18,"厨房  /  19.87°      PR-IQA 能筛出可信的视频监督吗？",32,bold=True)
label(1050,27,"第 70 帧    ·    512 × 320    ·    未遮挡视频    ·    实拍仅用于核验",18)
for i,(title,img) in enumerate([("Flash3D  初始渲染",a),("ViewCrafter  生成帧",v),("同机位实拍",gt),
                               ("Flash3D  质量图",heat(A)),("ViewCrafter  质量图",heat(V)),
                               ("候选监督区域  /  绿色保留 {:.2%}".format(keep.mean()),maskviz)]):
    x=24+(i%3)*528
    y=76+380*(i//3)
    label(x,y,title,22,bold=True)
    panel=Image.fromarray(img.copy())
    d=ImageDraw.Draw(panel)
    for b in boxes:
        d.rectangle(tuple(b),outline="#ff313f",width=3)
    page.paste(panel,(x,y+34))
for fn,img in [("quality_A",heat(A)),("quality_V",heat(V)),("selected",maskviz),("verified",truth)]:
    Image.fromarray(img).save(out/(fn+".png"))
label(24,839,"低  0",19)
bar=heat(np.tile(np.linspace(0,1,388),(18,1)))
page.paste(Image.fromarray(bar),(84,840))
label(482,839,"1  高",19)
label(562,839,"两图共用原始分数色标，亮黄代表高分。",19)
label(1080,839,"选中条件  视频分 ≥ 视频中位数且高于渲染分",19)
page.save(out/"comparison.png")
canvas(1536,837)
label(24,18,"红框核验  /  入选像素是否更接近实拍？",31,bold=True)
for x,c,s in [(803,"#08b18e","视频更近"),(1004,"#f79023","渲染更近"),(1199,"#b7bec7","平局"),(1320,"#39465a","未选中")]:
    draw.rectangle((x,28,x+22,50),fill=c)
    label(x+32,27,s,20)
for i,t in enumerate(["Flash3D","ViewCrafter","同机位实拍","入选像素核验"]):
    label(24+376*i,83,t,23,bold=True)
y=126
for j,(x1,y1,x2,y2) in enumerate(boxes):
    crop=np.s_[y1:y2+1,x1:x2+1]
    h=round(360*(y2-y1+1)/(x2-x1+1))
    for i,t in enumerate([a,v,gt,truth]):
        cut=Image.fromarray(t[crop]).resize((360,h),Image.Resampling.NEAREST if i==3 else Image.Resampling.BICUBIC)
        page.paste(cut,(24+376*i,y))
        draw.rectangle((24+376*i,y,383+376*i,y+h-1),outline="#ff313f",width=2)
    y+=h+17
    q=keep[crop]
    label(24,y,("上框" if j==0 else "下框")+f"    选中 {q.sum():,} / {q.size:,} 像素（{q.mean():.2%}）      入选像素中视频更接近实拍的比例为 {(gain[crop][q]>0).mean():.2%}",22,bold=True)
    y+=58
label(24,y-1,"核验按同位置 RGB 平均绝对误差计算。局部颜色更接近实拍，仍可能伴随物体形状或位置错误。",19)
page.crop((0,0,1536,min(y+45,837))).save(out/"details.png")
# Public summary contains derived heatmaps and masks only.
canvas(1616,634)
label(24,18,"厨房  /  19.87°     PR-IQA 筛选与几何可见性",32,bold=True)
label(1030,27,"第 70 帧    ·    未遮挡视频    ·    只评估监督选择，未优化 3DGS",18)
split=np.full(a.shape,[38,56,77],dtype="uint8")
split[regions["new"]]=[153,111,76]
split[edge]=[130,143,161]
split[keep]=[41,228,172]
for i,(title,img) in enumerate([("Flash3D  质量图",heat(A)),("ViewCrafter  质量图",heat(V)),("绿色为入选像素，棕色为新显露候选区",split)]):
    x=24+i*528
    label(x,78,title,22,bold=True)
    page.paste(Image.fromarray(img),(x,112))
    for x1,y1,x2,y2 in boxes:
        draw.rectangle((x+x1,112+y1,x+x2,112+y2),outline="#ff343e",width=3)
label(24,458,"低  0",19)
page.paste(Image.fromarray(bar),(84,459))
label(482,458,"1  高",19)
label(552,458,"同一色标，亮黄代表高分。红框是预设核验区域。",19)
label(1080,458,"深蓝为可见区，灰色为边界。入选像素覆盖底色。",18)
for i,(s,k) in enumerate([("全图","all"),("可见区内部","visible"),("新显露候选区内部","new")]):
    m=regions[k]
    q=m&keep
    x=24+i*528
    label(x,519,f"{s}    选中 {q.sum():,} / {m.sum():,} 像素",22,bold=True)
    label(x,565,f"覆盖 {q.sum()/m.sum():.2%}    入选中视频更接近实拍 {(gain[q]>0).mean():.2%}",20)
page.save(out/"summary.png")
