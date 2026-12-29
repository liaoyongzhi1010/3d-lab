"""Local comparison sheets. Run python -B inspect72/show.py [H05 X082 ...].

The masks, scores and comparison boxes are solely for display. GT does not
participate in box selection. No predictions are edited or overwritten.
"""
from functools import lru_cache
import argparse
import json
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OLD = Path(os.environ.get('CH3_PROJECT',str(ROOT.parent))) / "inspect69"
if not (OLD / 'archive/inspect65').exists():
    OLD = Path.home() / 'Documents/ChatGPT/3dgs/inspect69'
BASE = OLD / "archive/inspect65"
NAVY, GRAY, TEAL, PURPLE = "#132E46", "#50677D", "#007363", "#6350AD"
RED, BG, PAPER = "#EC2436", (34, 54, 75), "#F8FAFD"
FONT = os.environ.get("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
TILE, STEP, LEFT = 290, 297, 244
WIDTH = LEFT + STEP * 6 + 17


@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype(FONT, size, index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT, size)


def label(d, x, y, s, size=22, color=NAVY, bold=False, anchor="lm"):
    d.text((x, y), s, fill=color, font=font(size, bold), anchor=anchor)


def paste(panel, a, x, y, size=TILE):
    im = Image.fromarray(a) if isinstance(a, np.ndarray) else a
    panel.paste(im.resize((size, size), Image.Resampling.LANCZOS), (x, y))


def load_grid(path, depth):
    if not path.is_file():
        return None
    with Image.open(path) as im:
        if im.size != (640, 960):
            raise ValueError(f"Expected 640 by 960, found {im.size} in {path}")
        arr = np.asarray(im.convert("RGBA" if depth else "RGB"))
    return arr.reshape(3, 320, 2, 320, -1).transpose(0, 2, 1, 3, 4).reshape(6, 320, 320, -1)


def input_image(path):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    out = Image.new("RGB", rgba.size, "#E4EBEF")
    out.paste(rgba, mask=rgba.getchannel("A"))
    return out


def display(a):
    if a.shape[-1] == 3:
        return a
    return np.where(a[..., 3:] > 0, a[..., :3], np.asarray(BG, dtype=np.uint8))


def source_tiles(path):
    if not path.exists():
        return [None] * 3
    with np.load(path, allow_pickle=False) as data:
        fields = [np.asarray(data[k], dtype="f").squeeze() for k in ("source", "mono", "corrected")]
    z = np.stack(fields)
    if z.shape != (3, 320, 320):
        raise ValueError(f"Invalid source depth array {z.shape} in {path}")
    ok = np.isfinite(z) & (z > 0)
    if not ok.any():
        return [None] * 3
    lo, hi = np.min(z[ok]), np.max(z[ok])
    rgb = np.empty(z.shape + (3,), dtype=np.uint8)
    rgb[:] = BG
    rgb[ok] = np.rint((z[ok] - lo) * 255 / max(hi - lo, 1e-7)).clip(0, 255).astype("uint8")[:, None]
    return list(rgb)


def changes(f, p, depth):
    """Measure P vs F on the original full tiles. No GT or object-specific rule."""
    if p is None or f is None:
        return None, {}
    if depth:
        before, after = f[..., 3] > 0, p[..., 3] > 0
        gap = np.abs(f[..., 0].astype("f") - p[..., 0]) * (before & after)
        score = np.where(before != after, 64., np.maximum(gap - 2., 0.))
        # The heatmap shows a change of depth condition bytes, not a metric Z error.
        t = np.minimum(gap / 32., 1.)[..., None]
        heat = np.rint((1 - t) * [22, 37, 55] + t * [255, 228, 124]).astype("uint8")
        heat[after & ~before] = [31, 218, 180]
        heat[before & ~after] = [104, 161, 255]
    else:
        gap = np.abs(f.astype("f") - p).mean(-1)
        score = np.maximum(gap - 8., 0.)
        heat = None
    # Find a local 72 px square of high absolute difference, then show the same
    # location on all comparison rows. Repeated changes in one view count once.
    w = 72
    a = np.pad(score.astype("d"), ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2)
    sums = a[:, w:, w:] + a[:, :-w, :-w] - a[:, w:, :-w] - a[:, :-w, w:]
    best = sums.max((1, 2))
    boxes = {}
    for j in np.argsort(-best, kind="stable")[:2]:
        if best[j] <= 0:
            continue
        y, x = np.unravel_index(np.argmax(sums[j]), sums[j].shape)
        # Recenter on the weighted centroid to avoid boxes hanging off small changes.
        q = score[j, y:y+w, x:x+w]
        cx = x + np.average(np.arange(w), weights=q.sum(0))
        cy = y + np.average(np.arange(w), weights=q.sum(1))
        boxes[int(j)] = (int(np.clip(cx - w / 2, 2, 318 - w)),
                         int(np.clip(cy - w / 2, 2, 318 - w)), w)
    return heat, boxes


def mark(d, x, y, box):
    u, v, w = box
    l, t = x + round(u * TILE / 320), y + round(v * TILE / 320)
    r, b = l + round(w * TILE / 320), t + round(w * TILE / 320)
    for z in range(l, r, 12):
        for yy in (t, b):
            d.line((z, yy, min(z + 7, r), yy), RED, 3)
    for z in range(t, b, 12):
        for xx in (l, r):
            d.line((xx, z, xx, min(z + 7, b)), RED, 3)


def draw(item, seed=None):
    depth = seed is None
    i = item["id"]
    base, cond = BASE / "bases" / i, ROOT / "conditions" / i
    tag = i if depth else f"{i}-{seed}"
    runs = cond if depth else ROOT / "runs" / tag
    ref = BASE / "runs" / tag
    paths = {"F": base / "raw.png" if depth else ref / "F.png",
             "B": runs / "B.png", "P": runs / "P.png",
             "GT": OLD / "conditions" / i / "O.png" if depth else base / "GT.png"}
    if (runs/'U.png').exists():
        paths['U']=runs/'U.png'
    if (runs/'G.png').exists():
        paths['G']=runs/'G.png'
    if not depth:
        paths["A"] = ref / "A.png"
    if not (paths["B"].exists() or paths["P"].exists() or (depth and (cond / "src.npz").exists())):
        return None
    data = {k: load_grid(p, depth) for k, p in paths.items()}
    heat, boxes = changes(data["F"], data["P"], depth)
    order = ["F", "B", "P", "GT"] if depth else ["A", "F", "B", "P", "GT"]
    if "U" in paths:order.insert(order.index("P"),"U")
    if "G" in paths:order.insert(order.index("B"),"G")
    if heat is not None:
        order.append("diff")
        data["diff"] = heat
    labels = {
        "A": ("无深度引导", "Zero123++", NAVY),
        "F": ("固定引导", "原始 TGS", NAVY),
        "G": ("基础校正", "关闭两项设计", PURPLE),
        "B": ("固定位移上限", "保留局部筛选", PURPLE),
        "U": ("去掉局部筛选", "保留视角自适应", PURPLE),
        "P": ("完整校正", "局部筛选＋自适应", TEAL),
        "GT": ("真值", "仅供核对", GRAY),
        "diff": ("条件变化", "P 与 F 的差值", NAVY),
    }
    source = input_image(base / "input.png")
    y0 = 471 if depth else 132
    panel = Image.new("RGB", (WIDTH, y0 + len(order) * STEP + 88), PAPER)
    d = ImageDraw.Draw(panel)
    heading = "三维高斯校正与六视角深度" if depth else "六视图生成对比"
    label(d, 25, 43, f"{i}   {item.get('label', '')}    /    {heading}", 33, NAVY, True)
    subtitle = ("输入机位共用深度色阶     ·     深蓝为背景" if depth else
                f"Zero123++ v1.1     ·     引导强度 0.75     ·     36 步     ·     种子 {seed}")
    label(d, WIDTH-25, 43, subtitle, 22, GRAY, False, "rm")
    d.line((24, 81, WIDTH-24, 81), "#C8D7E3", 2)
    if depth:
        tiles = [source] + source_tiles(cond / "src.npz")
        titles = ["输入原图", "输入机位   /   原始 TGS", "输入机位   /   对齐 MoGe", "输入机位   /   校正后"]
        for idx, (title, tile) in enumerate(zip(titles, tiles)):
            x = LEFT + STEP * idx
            label(d, x + TILE // 2, 111, title, 21, TEAL if idx == 3 else NAVY, True, "mm")
            if tile is not None:
                paste(panel, tile, x+5, 136, TILE - 10)
            else:
                label(d, x + TILE//2, 268, "待传回", 23, GRAY, False, "mm")
        label(d, 24, 193, "01", 29, TEAL, True)
        label(d, 24, 235, "单图几何", 26, NAVY, True)
        label(d, 24, 438, "02   六视角深度", 22, NAVY, True)
        x = LEFT + STEP * 4 + 35
        label(d, x, 161, "末行显示 P 相对 F 的条件变化", 23, NAVY, True)
        for n, (color, txt) in enumerate([("#FFE47C", "共同前景的深度编码绝对差"),
                                         ("#1FDAB4", "P 新增的前景"), ("#68A1FF", "P 减少的前景")]):
            y = 210 + n * 40
            d.rounded_rectangle((x, y-9, x+25, y+9), radius=3, fill=color)
            label(d, x+41, y, txt, 21, GRAY)
        label(d, x, 344, "黄色越亮，差值越大，32 级及以上饱和。", 19, GRAY)
        label(d, x, 380, "六视角逐格归一化，差值不等同于物理距离。", 19, GRAY)
        if heat is None:
            d.rectangle((x-5, 121, WIDTH-15, 411), fill=PAPER)
            label(d, x, 235, "待完整条件传回后计算差值", 22, GRAY)
    else:
        label(d, LEFT // 2, 107, "输入原图", 22, NAVY, True, "mm")
        paste(panel, source, 24, y0, LEFT - 49)
    for j in range(6):
        angle = "+30°" if j % 2 == 0 else "-20°"
        label(d, LEFT + STEP*j + TILE//2, y0-27, f"V{j+1}     {30+j*60}°   /   {angle}", 21, NAVY, True, "mm")
    for n, arm in enumerate(order):
        y = y0 + n * STEP
        main, sub, color = labels[arm]
        text_y = y + (TILE - 62 if not depth and n == 0 else TILE//2 - 19)
        label(d, 22, text_y, (arm+"   " if arm != "diff" else "") + main, 24, color, True)
        label(d, 22, text_y + 39, sub, 20, GRAY)
        if data[arm] is None:
            d.rectangle((LEFT, y, WIDTH-24, y+TILE), fill="#EDF2F6")
            label(d, (LEFT+WIDTH)//2, y+TILE//2, "待传回", 22, GRAY, False, "mm")
            continue
        for j, tile in enumerate(display(data[arm])):
            x = LEFT + j * STEP
            paste(panel, tile, x, y)
            if j in boxes and arm != "diff":
                mark(d, x, y, boxes[j])
    foot = ("红框标记 P 与 F 局部变化较大的区域，最多两个视角，未使用 GT 选框，不能据此判定修复成功。"
            if boxes else "未标出明显变化区域，或 P 与 F 尚未全部传回。")
    foot += "   " + ("下方六视角按各自的前景深度范围编码。" if depth else "请区分正常遮挡、共同错误和视图之间的冲突。")
    label(d, 24, panel.height-48, foot, 22, GRAY)
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ids", nargs="*", help="Only these object IDs (default all)")
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    manifest = ROOT / "plan.json"
    if not manifest.exists():
        manifest = ROOT.parent / "inspect70/plan.json"
    for item in json.loads(manifest.read_text()):
        i = item["id"]
        if args.ids and i not in args.ids:
            continue
        seeds = set(item.get("seeds", []))
        seeds.update(int(p.name.split("-")[-1]) for p in (ROOT / "runs").glob(f"{i}-*")
                     if p.name.split("-")[-1].isdigit())
        for seed in [None, *sorted(seeds)]:
            stem = i if seed is None else f"{i}-{seed}"
            try:
                panel = draw(item, seed)
            except (FileNotFoundError, OSError, EOFError, BadZipFile) as exc:
                print("Incomplete files, will retry on next run", stem, exc)
                continue
            if panel is None:
                continue
            args.out.mkdir(parents=True, exist_ok=True)
            dst = args.out / (stem + ".jpg")
            temp = dst.with_suffix(".part")
            panel.save(temp, format="JPEG", quality=95, subsampling=0)
            temp.replace(dst)
            print(dst, flush=True)


if __name__ == "__main__":
    main()
