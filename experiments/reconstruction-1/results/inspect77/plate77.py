"""Create matched six-view and novel-camera plates. Run plate77.py [ID-SEED ...] [--force].

The existing inspect69 archive and inspect75 regions live under CH3_PROJECT (parent
directory by default). Image-only input IDs are never inferred from nearby runs.
All annotations are display-only. A newly available optional GT triggers a rebuild.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("CH3_PROJECT", ROOT.parent))
ARCH = PROJECT / "inspect69/archive"
MATCHED = PROJECT / "inspect69/data/matched.csv"
REGIONS = PROJECT / "inspect75/regions.json"
ANGLES = [(90, 0), (270, 0), (115, 12), (190, 15), (305, 0), (40, 0)]
GEN = [(30, 30), (90, -20), (150, 30), (210, -20), (270, 30), (330, -20)]
INK, SLATE, BLUE, TEAL = "#122E44", "#415C71", "#28589B", "#00695F"
RED, LINE = "#BB1230", "#D2DEE5"
BG, COOL, PALE = "#F1F6F9", "#EEF5FF", "#E8F6F2"
TILE, PITCH, LEFT = 320, 328, 423
WIDTH = LEFT+5*PITCH+TILE+28
FIRST = 205
SECOND = FIRST+4*PITCH+146
FONT = os.environ.get("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows():
    with MATCHED.open(encoding="utf-8-sig", newline="") as f:
        result = list(csv.DictReader(f))
    keyed = {r["id"] + "-" + r["seed"]: r for r in result}
    assert len(keyed) == len(result)
    return keyed


def name(row):
    return {"H19": "反向举臂玩偶"}.get(row["id"], row["label"])


def files(tag, row):
    b = ARCH/"inspect65/bases"/row["id"]
    d = ROOT/"fields"/tag
    paths = {"input": b/"input.png", "reference": b/"reference.png",
             "gt": b/"GT.png", "depth_F": b/"raw.png"}
    novel=ROOT/"gt"/row["id"]/"novel.png"
    if novel.is_file():
        paths["novel_gt"]=novel
    for arm in "AF":
        p = ARCH/"inspect65/runs"/tag/(arm+".png")
        if arm == "A" and not p.is_file():
            p = ARCH/"inspect66/runs"/tag/"A.png"
        paths["sha_"+arm] = p
        paths[arm] = d/(arm+"-field.png")
        for key in ("field", "input"):
            meta = d/f"{arm}-{key}.json"
            if meta.is_file():
                paths[arm+"-"+key] = meta
    return paths


def check(paths, row):
    for k in ("input", "reference", "gt", "depth_F", "sha_A", "sha_F"):
        assert digest(paths[k]) == row[k], paths[k]
    for arm in "AF":
        assert row["status_"+arm] == "verified"
        for kind in ("field", "input"):
            path = paths.get(arm+"-"+kind)
            if path is None:
                continue
            meta = read(path)
            if "source" in meta:
                assert meta["source"] == row["sha_"+arm], path
            if kind == "field":
                if "arm" in meta:
                    assert meta["arm"] == arm, path
                if "angles" in meta:
                    assert [tuple(a) for a in meta["angles"]] == ANGLES, path
                if "render" in meta:
                    assert digest(paths[arm]) == meta["render"], path
            elif "mask" in meta:
                mask = path.with_name(arm+"-masks.png")
                if mask.is_file():
                    assert digest(mask) == meta["mask"], path


def six(path, strip=False):
    with Image.open(path) as src:
        assert src.size == ((1920, 320) if strip else (640, 960)), path
        rgb = src.convert("RGB")
    cols = 6 if strip else 2
    for i in range(6):
        x, y = (i % cols)*TILE, (i//cols)*TILE
        yield rgb.crop((x, y, x+TILE, y+TILE))


@lru_cache(None)
def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT, size, index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT, size)


def label(d, x, y, title, size=25, color=INK, bold=False, anchor="mm"):
    d.text((x,y), title, font=font(size,bold), fill=color, anchor=anchor)


def dash(d, x, y, w, h):
    for color, thickness in (("white",6), ("#ED1836",4)):
        for p in range(x, x+w, 15):
            for z in (y, y+h):
                d.line((p, z, min(p+9,x+w), z), color, thickness)
        for p in range(y, y+h, 15):
            for z in (x, x+w):
                d.line((z, p, z, min(p+9,y+h)), color, thickness)


def header(d, top, num, title, cameras, subtitle, color):
    d.line((28,top-110,WIDTH-29,top-110), LINE, 2)
    label(d, 32, top-68, f"{num}   {title}", 33, color, True, "lm")
    label(d, WIDTH-30, top-66, subtitle, 24, SLATE, False, "rm")
    for i,(a,e) in enumerate(cameras):
        x = LEFT + i*PITCH + 160
        mark = ("V" if num=="01" else "N")+str(i+1)
        label(d,x,top-24,f"{mark}      {a}°  /  {e}°",23,INK,True)


def method(d, top, arm, extra=()):
    title,color,bg = {"A":("无引导",BLUE,COOL), "F":("固定深度引导",TEAL,PALE),
                      "GT":("真实值",SLATE,BG)}[arm]
    d.rounded_rectangle((28,top,LEFT-13,top+319),10,fill=bg)
    m=(LEFT+14)//2
    label(d,m,top+67,arm,48,color,True)
    label(d,m,top+136,title,33,color,True)
    for j,t in enumerate(extra):
        label(d,m,top+211+46*j,t,24,SLATE)


def plate(row, paths, boxes):
    has_gt = "novel_gt" in paths
    foot = SECOND + PITCH*(3 if has_gt else 2) + 16
    img = Image.new("RGB",(WIDTH,foot+112),"white")
    d = ImageDraw.Draw(img)
    label(d,30,47,f"{name(row)}    /    {row['id']}",40,INK,True,"lm")
    label(d,WIDTH-29,47,f"种子 {row['seed']}     ·     Zero123++ v1.1     ·     36 步     ·     F 控制强度 0.75",
          28,SLATE,False,"rm")
    header(d,FIRST,"01","六视图生成",GEN,
           "同一输入与种子     ·     V1 至 V6 按生成顺序排列     ·     方位角 / 仰角",BLUE)
    with Image.open(paths["input"]) as src:
        ref=src.convert("RGBA").resize((220,220),Image.Resampling.LANCZOS)
    d.rounded_rectangle((28,FIRST,LEFT-13,FIRST+319),10,fill=BG)
    img.paste(ref,(42,FIRST+70),ref.getchannel("A"))
    label(d,152,FIRST+37,"输入原图",25,INK,True)
    d.line((276,FIRST+55,276,FIRST+264),LINE,2)
    label(d,342,FIRST+123,"TGS",29,TEAL,True)
    label(d,342,FIRST+168,"深度图",25,TEAL,True)
    label(d,342,FIRST+221,"仅 F 使用",21,SLATE)
    for j,key in enumerate(("depth_F","sha_A","sha_F","gt")):
        y = FIRST+j*PITCH
        if j in (1,2):
            a=key[-1]
            method(d,y,a,[f"MEt3R    {float(row['met3r_'+a]):.5f}", f"LPIPS    {float(row['lpips_'+a]):.5f}"])
        elif j==3:
            method(d,y,"GT",["生成机位", "仅用于评估"])
        for i,tile in enumerate(six(paths[key])):
            x=LEFT+i*PITCH
            img.paste(tile,(x,y))
            if j and str(i+1) in boxes:
                u,v,w,h = boxes[str(i+1)]
                assert 0 <= u < u+w <= 320 and 0 <= v < v+h <= 320
                dash(d,x+u,y+v,w,h)
    header(d,SECOND,"02","最终 3DGS 的新机位渲染",ANGLES,
           "U²-Net 分割前景    /    FreeSplatter-O 重建     ·     N1 至 N6 为另一组相机",TEAL)
    for j,key in enumerate(["A","F"]+(["novel_gt"] if has_gt else [])):
        y=SECOND+j*PITCH
        if key=="novel_gt":
            method(d,y,"GT",["新机位","仅用于评估"])
        else:
            extra=["FreeSplatter-O","新机位渲染"]
            if key+"-field" in paths:
                m=read(paths[key+"-field"])
                if "splats" in m:
                    extra[1]=f"{m['splats']:,} 个高斯"
            method(d,y,key,extra)
        for i,tile in enumerate(six(paths[key],True)):
            img.paste(tile,(LEFT+i*PITCH,y))
    d.line((28,foot,WIDTH-28,foot),LINE,2)
    label(d,31,foot+34,"上部比较同一生成机位的图像，下部比较同一新机位的重建渲染。V 与 N 的同列机位不同。",24,INK,False,"lm")
    note="红框沿用生成阶段的观察区，仅供定位，不移植到新机位。" if boxes else ""
    label(d,31,foot+79,note+"MEt3R 与 LPIPS 均为生成阶段的均值，越低越好。",23,SLATE,False,"lm")
    return img


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="*")
    p.add_argument("--force",action="store_true",help="Regenerate existing plates")
    args=p.parse_args()
    plan=rows()
    unknown=set(args.tags)-set(plan)
    if unknown:
        p.error(f"Unknown object/seed {sorted(unknown)}")
    out=ROOT/"plates"
    out.mkdir(exist_ok=True)
    regions=read(REGIONS)
    done,skipped,pending=0,0,0
    for tag in args.tags or plan:
        row=plan[tag]
        paths=files(tag,row)
        if any(not paths[a].is_file() for a in "AF"):
            pending+=1
            continue
        dest=out/(tag+".jpg")
        watches=[Path(__file__),MATCHED,REGIONS,*paths.values()]
        if not args.force and dest.is_file() and all(q.stat().st_mtime_ns<=dest.stat().st_mtime_ns for q in watches):
            skipped+=1
            continue
        check(paths,row)
        image=plate(row,paths,regions.get(row["id"],{}).get("query",{}))
        tmp=dest.with_suffix(".tmp")
        image.save(tmp,format="JPEG",quality=95,subsampling=0,optimize=True)
        tmp.replace(dest)
        done+=1
        print(dest,flush=True)
    print(f"Plates written {done}, up to date {skipped}, pending {pending}")


if __name__=="__main__":
    main()
