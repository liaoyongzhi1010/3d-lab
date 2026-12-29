"""Visualize two archived F seeds for one query region and their measured attention.

Example: python3 -B board75.py H05 4 42 123
Set CH3_PROJECT to the directory containing inspect69 if the archive is elsewhere.
Set CJK_FONT to a Chinese-capable font if Hiragino Sans GB is unavailable.
No files are read from other experiments except the original F images and metadata.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ARCH = Path(os.environ.get("CH3_PROJECT", ROOT.parent)) / "inspect69/archive/inspect65"
NAVY, MUTED, BLUE, TEAL = "#132D45", "#435F76", "#245FA3", "#00776A"
RED, RULE, FILL = "#BD1B30", "#C9D9E3", "#F1F6F9"
FONT = os.environ.get("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
WIDTH, HEIGHT = 2280, 1290
START, STRIDE, N = 935, 220, 198
LU = Image.Resampling.LANCZOS
PALETTE = np.array([[11, 17, 46], [43, 35, 99], [103, 44, 124],
                    [172, 54, 109], [231, 94, 76], [250, 168, 79], [254, 247, 170]])
NAMES = {"H05": "举手玩偶", "H19": "反向举臂玩偶", "H14": "伸手玩偶", "H01": "正面挥手",
         "H13": "举臂玩偶", "H15": "侧面举臂", "H04": "机器人", "H02": "小狗",
         "X082": "六柱椅背", "N24": "五齿工具", "N10": "五灯支架", "X162": "恐龙"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT, size, index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT, size)


def text(d, x, y, s, size=25, color=NAVY, bold=False, anchor="mm"):
    d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)


def dash(d, x, y, w, h):
    for c, line in (("#FFF8F6", 6), ("#E81731", 4)):
        for i in range(x, x + w, 15):
            for j in (y, y + h):
                d.line((i, j, min(i + 9, x + w), j), c, line)
        for i in range(y, y + h, 15):
            for j in (x, x + w):
                d.line((j, i, j, min(i + 9, y + h)), c, line)


def flatten(path):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    flat = Image.new("RGB", rgba.size, "#E3EBF1")
    flat.paste(rgba, mask=rgba.getchannel("A"))
    return flat


def grid(path):
    with Image.open(path) as im:
        assert im.size == (640, 960), path
        cells = []
        for k in range(6):
            x, y = 320 * (k % 2), 320 * (k // 2)
            cells.append(im.crop((x, y, x + 320, y + 320)).convert("RGB"))
        return cells


def data(oid, seed, view):
    base = ARCH / "bases" / oid
    path = ARCH / "runs" / f"{oid}-{seed}" / "F.png"
    meta = read(path.with_suffix(".json"))
    assert (meta["arm"], meta["seed"], meta["steps"]) == ("F", seed, 36)
    assert meta["reference"] == digest(base / "reference.png")
    assert meta["depth"] == digest(base / "raw.png")
    assert meta["rgb"] == digest(path)
    assert meta.get("input", digest(base / "input.png")) == digest(base / "input.png")
    with np.load(ROOT / "maps" / f"{oid}-{seed}-v{view}.npz", allow_pickle=False) as z:
        roi = tuple(int(q) for q in z["roi"])
        x, y, w, h = roi
        assert 0 <= x < x + w <= 320 and 0 <= y < y + h <= 320
        a = np.asarray(z["avg"], dtype=np.float64)
        scope = str(z["scope"].item()) if "scope" in z else ""
        assert a.shape == (7, 32, 32), a.shape
        assert np.isfinite(a).all() and a.min() >= 0
        assert np.isclose(a.sum(), 1., atol=.001), a.sum()
    rec = ROOT / "records" / f"{oid}-{seed}" / "result.json"
    if rec.exists():
        replay = read(rec)
        assert replay["rgb"] == meta["rgb"] and replay["seed"] == seed
        if replay["maximum"] > 0:
            path = rec.with_name("replay.png")
            assert path.is_file(), "Replayed RGB differs from archive. Use actual replay image."
    images = grid(path) + [flatten(base / "reference.png")]
    return {"seed": seed, "avg": a, "images": images, "roi": roi, "scope": scope}


def colors(vals, peak):
    # A shared scale across both seeds and all external keys. Preserve raw masses.
    ratio = np.log1p(vals * 7 * 32 ** 2) / np.log1p(peak * 7 * 32 ** 2)
    axis = np.linspace(0, 1, len(PALETTE))
    rgb = np.stack([np.interp(ratio, axis, v) for v in PALETTE.T], axis=-1)
    return Image.fromarray(np.rint(rgb).astype("uint8"))


def tile(canvas, im, cx, top, size, box=None):
    x = cx - size // 2
    canvas.paste(im.resize((size, size), LU), (x, top))
    if box:
        a, b, w, h = [round(v * size / 320) for v in box]
        dash(ImageDraw.Draw(canvas), x + a, top + b, w, h)


def closeup(im, roi):
    a, b, w, h = roi
    q = im.crop((a, b, a + w, b + h))
    f = min(242 / w, 242 / h)
    return q.resize((round(f * w), round(f * h)), LU)


def ref_mass(att, box):
    """Divide cell weight in proportion to intersection area. Box units are 1/320."""
    x, y, w, h = box
    l = np.arange(32) * 10
    dx = (np.minimum(l + 10, x + w) - np.maximum(l, x)).clip(0, 10)
    dy = (np.minimum(l + 10, y + h) - np.maximum(l, y)).clip(0, 10)
    return float(dy @ att @ dx) / 100


def ref_outline(d, left, top, box):
    a, b, w, h = box
    x1, x2 = left + round(a*N/320), left + round((a+w)*N/320)
    y1, y2 = top + round(b*N/320), top + round((b+h)*N/320)
    d.rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), outline="#052C44", width=4)
    d.rectangle((x1 - 2, y1 - 2, x2 + 2, y2 + 2), outline="#29F4E5", width=2)


def render(oid, view, rows, detail=None):
    assert 1 <= view <= 6 and len(rows) == 2 and rows[0]["seed"] != rows[1]["seed"]
    roi = rows[0]["roi"]
    assert rows[1]["roi"] == roi
    assert rows[0]["scope"] == rows[1]["scope"]
    base = ARCH / "bases" / oid
    source, gt = flatten(base / "input.png"), grid(base / "GT.png")[view - 1]
    external = [i for i in range(7) if i != view - 1]
    peak = max(r["avg"][external].max() for r in rows)
    if peak <= 0:
        raise ValueError("No external attention in either row")
    regions = ROOT / "regions.json"
    ref = read(regions).get(oid, {}).get("ref") if regions.exists() else None
    c = Image.new("RGB", (WIDTH, HEIGHT + (80 if ref else 0)), "white")
    d = ImageDraw.Draw(c)
    text(d, 28, 49, f"{NAMES.get(oid, oid)}   /   {oid}   ·   V{view} 局部注意力", 41, NAVY, True, "lm")
    text(d, WIDTH - 30, 49, "Zero123++ v1.1    /    F 固定深度引导 0.75    /    36 步",
         26, MUTED, False, "rm")
    d.line((28, 94, WIDTH - 28, 94), RULE, 2)
    text(d, 28, 132, "相同输入、深度和查询窗口", 30, NAVY, True, "lm")
    dash(d, 499, 117, 41, 28)
    text(d, 555, 132, "红框为查询区域", 25, RED, False, "lm")
    text(d, START, 132, "读取其他机位和参考图的注意力", 30, NAVY, True, "lm")
    text(d, WIDTH-30, 132, "上排为原图，下排为对应热力图", 24, MUTED, False, "rm")
    d.line((908, 115, 908, 1090), RULE, 2)
    for j, idx in enumerate(external):
        cx = START + j * STRIDE + N // 2
        text(d, cx, 187, "彩色参考图" if idx == 6 else f"V{idx+1}",
             27, TEAL if idx == 6 else NAVY, True)
    for k, row in enumerate(rows):
        y = 216 + k * 454
        if k:
            d.line((28, y - 10, WIDTH - 28, y - 10), RULE, 2)
        seed, att = row["seed"], row["avg"]
        masses = att.sum((1, 2))
        query = row["images"][view - 1]
        text(d, 154, y + 28, "输入原图" if not k else f"V{view}　GT 真值", 26, NAVY, True)
        text(d, 462, y + 28, f"V{view}　F   /   种子 {seed}", 28, BLUE, True)
        text(d, 761, y + 28, "红框放大", 25, RED, True)
        tile(c, source if not k else gt, 154, y + 86, 250, roi if k else None)
        tile(c, query, 462, y + 51, 320, roi)
        piece = closeup(query, roi)
        c.paste(piece, (761 - piece.width // 2, y + 211 - piece.height // 2))
        text(d, 154, y + 400, "仅供核对" if k else "两组共用", 23, MUTED)
        text(d, 462, y + 400, f"本视角合计 {masses[view-1]:.2%}", 24, BLUE, True)
        text(d, 761, y + 400, f"其他视角 {masses[external[:-1]].sum():.2%}", 23, MUTED)
        for j, idx in enumerate(external):
            x = START + j * STRIDE
            tile(c, row["images"][idx], x + N // 2, y, N)
            heat = colors(att[idx], peak).resize((N, N), Image.Resampling.NEAREST)
            c.paste(heat, (x, y + N + 4))
            if ref and idx == 6:
                ref_outline(d, x, y, ref)
                ref_outline(d, x, y + N + 4, ref)
            text(d, x + N // 2, y + 420, f"{masses[idx]:.2%}", 25, TEAL if idx == 6 else NAVY, True)
    d.rounded_rectangle((24, 1126, WIDTH - 24, HEIGHT - 18), 13, fill=FILL)
    text(d, 48, 1167, "单个显示网格的权重", 23, NAVY, True, "lm")
    point = np.expm1(np.linspace(0, np.log1p(peak * 7168), 380)) / 7168
    scale = colors(point[None, :], peak).resize((380, 22), Image.Resampling.NEAREST)
    c.paste(scale, (58, 1192))
    text(d, 58, 1235, "0", 21, MUTED, False, "lm")
    text(d, 248, 1235, f"{point[190]:.4%}", 21, MUTED)
    text(d, 438, 1235, f"{peak:.4%}", 21, MUTED, False, "rm")
    text(d, 500, 1158, "两组共用对数色阶，越亮表示权重越大。每幅热力图下标出该图占全部注意力的比例。", 24, NAVY, False, "lm")
    text(d, 500, 1199, "本视角含窗口自身的局部注意力，仅列总量。热力图记录模型的信息分配，无法单独证明错误成因。", 24, NAVY, False, "lm")
    context = detail or rows[0]["scope"] or "相同查询区域取平均"
    text(d, 500, 1240, context + "　·　各机位由 20 × 20 换算至 32 × 32，权重总和不变。参考图为 32 × 32。", 22, MUTED, False, "lm")
    if ref:
        text(d, 48, 1317, "参考图青框内的注意力占比", 26, TEAL, True, "lm")
        for r, x in zip(rows, [500, 930]):
            fraction = ref_mass(r["avg"][6], ref)
            text(d, x, 1317, f"种子 {r['seed']}    {fraction:.4%}", 30, TEAL, True, "lm")
        text(d, WIDTH - 48, 1317, "按与青框的交叠面积加权，占所有位置的注意力总量。", 23, MUTED, False, "rm")
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("view", type=int, choices=range(1, 7))
    p.add_argument("seed1", type=int)
    p.add_argument("seed2", type=int)
    p.add_argument("--detail", help="Short method and sampling description")
    args = p.parse_args()
    rows = [data(args.id, s, args.view) for s in (args.seed1, args.seed2)]
    img = render(args.id, args.view, rows, args.detail)
    dest = ROOT / "boards" / f"{args.id}-v{args.view}-{args.seed1}-{args.seed2}.jpg"
    dest.parent.mkdir(exist_ok=True)
    img.save(dest, quality=96, subsampling=0, optimize=True)
    print(dest)


if __name__ == "__main__":
    main()
