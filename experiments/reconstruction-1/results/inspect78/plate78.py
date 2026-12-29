"""Assemble three-way six-view figures for inspect78. No network or GPU required.

From inspect78: python3 -B plate78.py [X216-2026 ...] [--group side] [--arm F]
Then python3 -B gallery78.py. Copies of index.html and plates/ work offline.
CH3_PROJECT can point at the parent of inspect77 and inspect69. For custom
layouts use CH3_BASELINE (inspect77) or CH3_ARCHIVE (inspect69/archive).
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("CH3_PROJECT", ROOT.parent))
BASE = Path(os.environ.get("CH3_BASELINE", PROJECT / "inspect77"))
ARCHIVE = Path(os.environ.get("CH3_ARCHIVE", PROJECT / "inspect69/archive"))
GROUPS = {"main": "开发集", "transfer": "新增物体 · 原机位", "side": "新增物体 · 输入转 90°"}
ARMS = {"A": "无引导", "F": "固定深度引导 0.75"}
MODELS = ("FreeSplatter-O", "DA3 · 自估机位", "DA3 · 机位条件")
DA3 = "DA3-Giant-1.1"
NAMES = dict(zip(("Q01","Q02","Q03","Q04","Q05","Q06"),
                 ("狮子","双肩背包","咖啡杯","快艇","消防车","橡胶锤")))
NAMES["H19"] = "反向举臂玩偶"
GEN = [[30,30],[90,-20],[150,30],[210,-20],[270,30],[330,-20]]
NOVEL = [[90,0],[270,0],[115,12],[190,15],[305,0],[40,0]]
SCHEMA = "backend78-v2"
FONT = os.environ.get("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
INK, SLATE, LINE = "#142F42", "#4C6274", "#D2E0E7"
TEAL, BLUE, WARM = "#00685D", "#21539A", "#85491E"
TILE, GAP, LEFT = 320, 8, 412
X = [LEFT+(TILE+GAP)*i for i in range(6)]
Y = [206,534,1020,1348,1676,2004]
WIDTH, HEIGHT = X[-1]+TILE+28, Y[-1]+TILE+108
REF = [111, Y[0]+71, 206]
LAYOUT = dict(width=WIDTH, height=HEIGHT, x=X, y=Y, tile=TILE, ref=REF)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, what):
    if not condition:
        raise ValueError(f"Inconsistent comparison source: {what}")


def subjects(group):
    rel = "" if group == "main" else group
    old, new = BASE/rel, ROOT/rel
    labels = NAMES.copy()
    if group == "main":
        with (old/"stage-objects.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                labels.setdefault(row["id"], row["label"])
    seen = set()
    for entry in read(old/"plan.json"):
        oid, seed = entry["id"], int(entry["seed"])
        tag = f"{oid}-{seed}"
        require(re.fullmatch(r"[A-Z][0-9]+-[0-9]+", tag) and tag not in seen, tag)
        seen.add(tag)
        b = (ARCHIVE/"inspect65/bases" if group == "main" else old/"bases")/oid
        yield entry, tag, labels[oid], old, new, b


def scores(path, entry, gt, arm, source):
    """Only include numbers when the matched evaluation has completed."""
    if not path.is_file():
        return None
    data = read(path)
    require(data["id"] == entry["id"] and int(data["seed"]) == int(entry["seed"])
            and data["angles"] == NOVEL and data["gt"] == gt["rgb"] and data["gtmask"] == gt["mask"], path)
    if arm not in data:
        return None
    item = data[arm]
    views = item["views"]
    require(item["render"] == source and [v["view"] for v in views] == list(range(1,7)), path)
    result = [[float(v[k]) for k in ("iou","lpips","psnr")] for v in views]
    require(all(math.isfinite(x) for row in result for x in row), path)
    return result


def mean_values(obs):
    return [fmean(v) for v in zip(*obs)]


def collect(group, subject, arm):
    entry, tag, title, old, new, b = subject
    oid, seed = entry["id"], str(entry["seed"])
    conditioned = ROOT/"conditioned"/new.relative_to(ROOT)
    series = (("fs",old,None),("da",new,"unposed"),("posed",conditioned,"pose-conditioned"))
    for _, directory, _ in series:
        ready = directory/"fields"/tag/(arm+"-field.json")
        if not (ready.is_file() and ready.with_suffix(".png").is_file()):
            return None
    raw = (ARCHIVE if group == "main" else old) / entry[arm][0]
    obs = old/"gt"/oid
    truth = read(obs/"meta.json")
    require(truth["id"] == oid and truth["source_verified"] and truth["angles"] == NOVEL
            and truth["verified_standard_views"] == 6, obs)
    if group == "side":
        require(truth["camera_az_el"] == [90,0], obs)
    files = dict(input=b/"input.png", v=raw, vgt=b/"GT.png", ngt=obs/"novel.png")
    checks = dict(input=truth["input"], v=entry[arm][1], vgt=truth["gt"], ngt=truth["rgb"])
    measurements = []
    checkpoint = None
    for method, directory, mode in series:
        marker = directory/"fields"/tag/(arm+"-field.json")
        m = read(marker)
        require(m["arm"] == arm and m["source"] == checks["v"] and m["angles"] == NOVEL, marker)
        if mode is not None:
            require(m["id"] == oid and str(m["seed"]) == seed and
                    m["model"].lower() == DA3.lower() and m["mode"] == mode, marker)
            if checkpoint is None:
                checkpoint = m["checkpoint"]
            require(m["checkpoint"] == checkpoint, marker)
            shared = old/"fields"/tag
            require(m["mask_sha"] == digest(shared/(arm+"-masks.png")) ==
                    read(shared/(arm+"-input.json"))["mask"], marker)
        files[method] = marker.with_suffix(".png")
        checks[method] = m["render"]
        measurements.append(scores(directory/"novel"/tag/"metrics.json",entry,truth,arm,m["render"]))
    for key,path in files.items():
        require(digest(path) == checks[key], path)
    rec = dict(schema=SCHEMA, group=group, id=oid, seed=seed, title=title, arm=arm,
               path=f"plates/{group}-{tag}-{arm}.jpg", scores=measurements, sha=checks,
               layout=LAYOUT, models=list(MODELS), script=digest(Path(__file__)))
    return files, rec


def metadata(path):
    with Image.open(path) as im:
        record = json.loads(im.info["comment"].decode("utf-8"))
        require(im.size == (WIDTH, HEIGHT) and record["schema"] == SCHEMA and
                record["layout"] == LAYOUT and record["models"] == list(MODELS) and
                len(record["scores"]) == len(MODELS) and
                record["path"] == "plates/"+path.name, path)
        return record


@lru_cache(None)
def font(size,bold=False):
    try:
        return ImageFont.truetype(FONT,size,index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT,size)


def tiles(path, strip):
    with Image.open(path) as src:
        require(src.size == ((1920,320) if strip else (640,960)),path)
        rgb = src.convert("RGB")
    cols = 6 if strip else 2
    for j in range(6):
        x, y = (j % cols)*320, (j // cols)*320
        yield rgb.crop((x,y,x+320,y+320))


def plate(files, r):
    page = Image.new("RGB",(WIDTH,HEIGHT),"white")
    draw = ImageDraw.Draw(page)
    def text(x,y,s,size=26,color=INK,bold=False,anchor="mm"):
        draw.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
    def header(row, name, note, mark, angles):
        top = Y[row]
        draw.line((28,top-116,WIDTH-28,top-116), LINE, 2)
        text(29,top-76,name,34,INK,True,"lm")
        text(WIDTH-29,top-74,note,25,SLATE,False,"rm")
        for i,(az,el) in enumerate(angles):
            text(X[i]+160,top-26,f"{mark}{i+1}     {az}°  /  {el}°",25,SLATE,True)
    arm = r["arm"]
    text(29,43,r["title"]+"    /    "+r["id"]+"     ·     "+GROUPS[r["group"]],38,INK,True,"lm")
    text(WIDTH-29,43,f"种子 {r['seed']}      ·      {arm}   {ARMS[arm]}",31,BLUE,True,"rm")
    header(0,"01   原始生成视图","三组重建共用相同六视图和前景     ·     角度为相对输入的方位角 / 仰角","V",GEN)
    header(2,"02   最终 3DGS 的新机位渲染","下方四行沿同一列比较     ·     新机位 N 与生成机位 V 的角度不同","N",NOVEL)
    cx = 214
    for j,key in enumerate(("v","vgt","fs","da","posed","ngt")):
        top = Y[j]
        fill = ["#EEF3F7","#F1F5F8","#EAF1FD","#FFF2E5","#E4F5F0","#F1F5F8"][j]
        draw.rounded_rectangle((28,top,LEFT-12,top+319),12,fill=fill)
        if j == 0:
            text(cx,top+36,"输入原图",26,INK,True)
            x,y,w = REF
            with Image.open(files["input"]) as source:
                ref = source.convert("RGBA").resize((w,w),Image.Resampling.LANCZOS)
            draw.rectangle((x,y,x+w-1,y+w-1),fill="#CBD8DE")
            page.paste(ref,(x,y),ref.getchannel("A"))
            text(cx,top+294,"Zero123++ v1.1",22,SLATE)
        elif j in (1,5):
            text(cx,top+91,"GT",42,SLATE,True)
            text(cx,top+162,("生成机位" if j == 1 else "新机位")+"真值",32,INK,True)
            text(cx,top+232,"仅供评估",25,SLATE)
        else:
            c = (BLUE,WARM,TEAL)[j-2]
            text(cx,top+47,"FreeSplatter-O" if j==2 else DA3,34,c,True)
            text(cx,top+99,"输入六张 RGB" if j==2 else ("自估机位" if j==3 else "给定机位条件"),25,c,True)
            values = r["scores"][j-2]
            if values is None:
                text(cx,top+174,"六个新机位",29,INK,True)
                text(cx,top+231,"评分待回传",25,SLATE)
            else:
                iou,lpips,psnr = mean_values(values)
                for k,s in enumerate((f"IoU ↑      {iou:.4f}",f"LPIPS ↓   {lpips:.4f}",f"PSNR ↑   {psnr:.2f} dB")):
                    text(cx,top+159+52*k,s,27,INK)
        for i,view in enumerate(tiles(files[key],j>=2)):
            page.paste(view,(X[i],top))
    draw.line((28,HEIGHT-82,WIDTH-28,HEIGHT-82), LINE, 2)
    text(28,HEIGHT-43,"机位条件采用生成视图的预设相机参数。各项指标为六个新机位的均值。IoU 比较前景轮廓，LPIPS 与 PSNR 比较同机位 RGB。",24,SLATE,False,"lm")
    return page


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("tags",nargs="*",help="ID-SEED, e.g. X216-2026 Q03-42")
    arg.add_argument("--group",choices=list(GROUPS))
    arg.add_argument("--arm",choices=("A","F"))
    arg.add_argument("--strict",action="store_true",help="Fail if any requested arm or score is missing")
    arg.add_argument("--force",action="store_true")
    args = arg.parse_args()
    (ROOT/"plates").mkdir(exist_ok=True)
    generated, cached, pending, unscored = 0,0,0,0
    unused = set(args.tags)
    for g in ([args.group] if args.group else GROUPS):
        for subject in subjects(g):
            tag = subject[1]
            if args.tags and tag not in args.tags:
                continue
            unused.discard(tag)
            for arm in (args.arm or "FA"):
                result = collect(g,subject,arm)
                if result is None:
                    pending+=1
                    continue
                files, rec = result
                unscored += int(None in rec["scores"])
                dest = ROOT/rec["path"]
                if not args.force and dest.is_file():
                    try:
                        previous = metadata(dest)
                    except (ValueError, KeyError, OSError):
                        previous = None
                    if previous == rec:
                        cached+=1
                        continue
                tmp = dest.with_suffix(".tmp")
                plate(files,rec).save(tmp,format="JPEG",quality=95,subsampling=0,optimize=True,
                                     comment=json.dumps(rec,ensure_ascii=False).encode("utf-8"))
                require(verify_temp(tmp,rec),tmp)
                tmp.replace(dest)
                generated+=1
    if unused:
        arg.error(f"Unrecognised tags: {sorted(unused)}")
    print(f"Figures written {generated}, current {cached}, waiting for renders {pending}, unscored {unscored}")
    if args.strict and (pending or unscored):
        raise SystemExit("Incomplete requested figures or scores")


def verify_temp(tmp,rec):
    with Image.open(tmp) as im:
        return im.size == (WIDTH,HEIGHT) and json.loads(im.info["comment"].decode("utf-8")) == rec


if __name__ == "__main__":
    main()
