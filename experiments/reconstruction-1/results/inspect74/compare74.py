"""Render matched A/F/G/U/GT comparison sheets for the three seeds.

Run python3 -B inspect74/compare74.py to refresh completed boards. Use
--expand to also show A/F/G/GT on the 20 remaining first-seed objects,
or pass object IDs and optionally --seed. Set CH3_PROJECT to the directory containing
inspect69, inspect70 and inspect72 when running from a copied experiment.
Inputs are immutable. Boxes and enlargement affect only the display copy.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("CH3_PROJECT", HERE.parent))
PILOT = PROJECT / "inspect72"
ARCHIVE = PROJECT / "inspect69/archive/inspect65"
sys.path.insert(0, str(PILOT))
from show import NAVY, GRAY, TEAL, PURPLE, input_image, label, load_grid
from compare_rgb import dashed

# Coordinates are loaded from the existing, shared annotations. The strip
# consistently enlarges the same annotated view for every seed and method.
FOCUS = {
    "H05": (4, "举手动作"),
    "X214": (5, "后腿与尾部"),
    "X082": (5, "椅背立柱"),
    "N10": (5, "灯头间隔"),
    "X212": (3, "翅膀轮廓"),
    "X162": (5, "腿与脚的连接"),
}
EXTRA = {
    "N24": (5, "齿间空隙"), "H19": (2, "头部背面"),
    "N18": (5, "椅背立柱"), "X217": (5, "夹具开口"),
    "X174": (5, "玩具车头部"), "N04": (5, "椅背立柱"),
    "N15": (2, "齿间空隙"), "X080": (5, "椅背立柱"),
    "X106": (5, "球头与立柱"), "H01": (1, "挥手动作"),
    "H13": (1, "举臂动作"), "H04": (4, "手臂与头部"),
}
METHODS = {
    "A":  ("无引导", "Zero123++", GRAY),
    "F":  ("固定引导", "原始 TGS", "#205DAB"),
    "G":  ("基础高斯校正", "固定位移上限", TEAL),
    "U":  ("视角自适应", "自适应位移上限", PURPLE),
    "GT": ("真实值", "仅供核对", GRAY),
}
N, STEP, TOP, LEFT = 320, 326, 153, 504
WIDTH = LEFT + 5*STEP + N + 25
RED = "#BD1B2F"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def matched(item, seed):
    oid = item["id"]
    tag = f"{oid}-{seed}"
    first = seed == item["seeds"][0]
    old, base = ARCHIVE / "runs" / tag, ARCHIVE / "bases" / oid
    root = PILOT if first and oid in FOCUS else HERE
    new = root / "runs" / tag
    # Never use a different seed or a different correction for a missing image.
    uncond = old if first else ARCHIVE.parent / "inspect66/runs" / tag
    paths = {"A": uncond / "A.png", "F": old / "F.png"}
    paths.update({k: new / f"{k}.png" for k in ("GU" if oid in FOCUS else "G")})
    if not all(p.is_file() and p.with_suffix(".json").is_file() for p in paths.values()):
        return None
    if not all((base/name).is_file() for name in ("input.png", "reference.png", "raw.png", "GT.png")):
        return None
    ref = sha(base / "reference.png")
    gt = sha(base / "GT.png")
    f = sha(paths["F"])
    conditions = PILOT / "conditions" / oid
    for k, img in paths.items():
        meta = read(img.with_suffix(".json"))
        expected = dict(arm=k, seed=seed, reference=ref, steps=36, rgb=sha(img))
        if k == "F":
            expected.update(depth=sha(base / "raw.png"))
        if k in ("G","U"):
            expected.update(id=oid, F_sha=f, depth=sha(conditions / f"{k}.png"), scale=0.75)
        for field, value in expected.items():
            if meta.get(field) != value:
                raise ValueError(f"{img}: unexpected {field}")
        scores = img.with_name(f"score_{k}.json")
        if k in ("A","F") and not scores.is_file():
            return None
        if scores.is_file():
            checked = read(scores)
            # Some legacy F scores use H05s123 or N10-123 as their ID.
            ids = {oid,tag,f"{oid}s{seed}"} if k=="F" else {oid}
            if checked.get("id") not in ids:
                raise ValueError(f"{scores}: unexpected object")
            for key,val in dict(seed=seed,arm=k,gt=gt,sha=expected["rgb"]).items():
                if checked.get(key) != val:
                    raise ValueError(f"{scores}: unexpected {key}")
    paths["GT"] = base / "GT.png"
    views = {k: [Image.fromarray(tile) for tile in load_grid(p, False)] for k,p in paths.items()}
    return input_image(base / "input.png"), views


def render(item, seed, boxes, source, rows):
    oid = item["id"]
    enlarged, focus = FOCUS.get(oid, EXTRA.get(oid, (None,None)))
    bottom = TOP + len(rows)*STEP - (STEP-N)
    board = Image.new("RGB", (WIDTH, bottom+(392 if enlarged else 24)), "white")
    d = ImageDraw.Draw(board)
    label(d,25,50,f"{item['label']}   /   {oid}",40,NAVY,True)
    label(d,540,51,f"种子 {seed}",29,GRAY)
    guided = "F、G、U" if "U" in rows else "F、G"
    label(d,790,51,f"Zero123++ v1.1    /    36 步    /    {guided} 深度引导强度均为 0.75",26,GRAY)
    if boxes:
        dashed(d,WIDTH-503,36,46,29)
        label(d,WIDTH-25,51,"红框沿用预先选定的观察区域",26,GRAY,anchor="rm")
    else:
        label(d,WIDTH-25,51,"未预选局部观察区域，展示完整视图",26,GRAY,anchor="rm")
    d.line((25,94,WIDTH-25,94),"#CEDBE4",2)
    label(d,153,124,"输入原图",26,NAVY,True,"mm")
    label(d,400,124,"方法",26,NAVY,True,"mm")
    for view in range(1,7):
        x = LEFT + STEP*(view-1)
        label(d,x+160,124,f"V{view}",29,RED if view in boxes else NAVY,True,"mm")
    mid = (TOP+bottom)//2
    board.paste(source.resize((264,264), Image.Resampling.LANCZOS), (21,mid-(176 if focus else 132)))
    if focus:
        label(d,153,mid+148,"观察部位",23,GRAY,False,"mm")
        label(d,153,mid+195,focus,30,NAVY,True,"mm")
    d.line((296,TOP,296,bottom),"#D6E2EA",2)
    for r,(k,images) in enumerate(rows.items()):
        y = TOP+r*STEP
        name,note,color = METHODS[k]
        label(d,400,y+102,k,48,color,True,"mm")
        label(d,400,y+166,name,28,color,True,"mm")
        label(d,400,y+214,note,22,GRAY,False,"mm")
        if r:
            d.line((310,y-3,LEFT-12,y-3),"#DFE8EF",2)
        for view,tile in enumerate(images,1):
            x = LEFT+STEP*(view-1)
            board.paste(tile,(x,y))
            if view in boxes:
                l,t,w,h = boxes[view]
                dashed(d,x+l,y+t,w,h)
    if not enlarged:
        return board
    # The bottom row is cut from the unannotated RGB source to preserve edges.
    l,t,w,h = boxes[enlarged]
    d.rounded_rectangle((21,bottom+20,WIDTH-21,bottom+372),12,fill="#F1F6F9")
    label(d,52,bottom+104,f"V{enlarged}   /   {focus}",33,NAVY,True)
    label(d,52,bottom+165,"同一红框区域等比例放大",25,GRAY)
    label(d,52,bottom+236,"红框仅用于定位。",24,GRAY)
    label(d,52,bottom+279,"请结合其他视角排除遮挡。",24,GRAY)
    sw = (WIDTH-LEFT-24)/len(rows)
    scale = min((sw-12)/w,270/h)
    outsize = round(w*scale), round(h*scale)
    for j,(k,images) in enumerate(rows.items()):
        name,_,color = METHODS[k]
        x = round(LEFT+(j+0.5)*sw)
        label(d,x,bottom+56,f"{k}   {name}",25,color,True,"mm")
        crop = images[enlarged-1].crop((l,t,l+w,t+h)).resize(outsize,Image.Resampling.LANCZOS)
        board.paste(crop,(x-crop.width//2,bottom+219-crop.height//2))
    return board


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids",nargs="*")
    p.add_argument("--seed",type=int)
    p.add_argument("--expand",action="store_true")
    args = p.parse_args()
    plan = {v["id"]: v for v in read(PILOT / "plan.json")}
    regions = read(PROJECT / "inspect70/boxes.json")
    dest = HERE / "boards"
    dest.mkdir(exist_ok=True)
    made = pending = 0
    for oid in args.ids or (plan if args.expand else FOCUS):
        item = plan[oid]
        boxes = {int(k): v for k,v in regions.get(oid,{}).items()}
        for seed in (item["seeds"] if oid in FOCUS else item["seeds"][:1]):
            if args.seed is not None and seed!=args.seed:
                continue
            data = matched(item,seed)
            if data is None:
                pending += 1
                continue
            board = render(item,seed,boxes,*data)
            board.save(dest / f"{oid}-{seed}.jpg",quality=95,subsampling=0,optimize=True)
            made += 1
    print(f"{made} complete boards, {pending} pending matched sets")


if __name__ == "__main__":
    main()
