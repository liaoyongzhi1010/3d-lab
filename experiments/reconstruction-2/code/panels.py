"""Side-by-side local diagnostic. No full-resolution RGB is included in the repository."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import sys,csv
p=Path(sys.argv[1])
def label(n):
    return ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",n)

def panel(filename,title,rows,boxes):
    out=Image.new("RGB",(16+528*len(rows[0]),64+368*len(rows)),"#f5f7fa")
    draw=ImageDraw.Draw(out)
    draw.text((16,12),title,font=label(24),fill="#132a40")
    for r,row in enumerate(rows):
        for c,(path,txt) in enumerate(row):
            im=Image.open(p/path).convert("RGB")
            x,y=16+528*c,88+368*r
            for b in boxes[r]:
                ImageDraw.Draw(im).rectangle(b,outline="#ff1a32",width=3)
            out.paste(im,(x,y))
            draw.text((x,y-34),txt,font=label(20),fill="#113d5e")
    out.save(p/filename)

if p.name=="20d86cff490c0c42":
    boxes=[[(50,170,146,316),(353,5,462,316)],[(30,174,134,316),(383,5,510,316)]]
    panel("video_compare.png","视频监督核验   /   验证集生成机位 17 和 27    ·    同机位实拍仅用于离线诊断",
          [[(f"A/{i}.png",f"粗渲染   ·   {i}"),(f"video/{i}.png","ViewCrafter"),(f"{i}.png","同机位实拍")] for i in [17,27]],boxes)
    panel("gate_compare.png","可信度核验   /   原图重投影空白处为黑色    ·    可信度由低到高为紫、绿、黄",
          [[(f"gates/warp_{i}.png",f"原图重投影   ·   {i}"),(f"video/{i}.png","ViewCrafter"),(f"gates/{i}.png","区域可信度 D")] for i in [17,27]],boxes)
    metrics={r["group"]:r for r in csv.DictReader((p/"views.csv").open()) if r["index"]=="26"}
    b=[(45,171,142,316),(381,5,510,316)]
    def tile(g):
        tag={"A":"初始","B":"单段等权","C":"固定分区","D":"门控","fixed_neighbor":"固定邻帧权重"}[g]
        a=metrics[g]
        return f"{g}/26.png",f"{tag}    {float(a['PSNR']):.2f} dB     LPIPS {float(a['LPIPS']):.3f}"
    panel("groups.png","走廊   /   真实留出 26   ·   每幅标注该视角的全图指标",
          [[("26.png","同机位实拍"),tile("A"),tile("B")],[tile("C"),tile("D"),tile("fixed_neighbor")]],[b,b])
