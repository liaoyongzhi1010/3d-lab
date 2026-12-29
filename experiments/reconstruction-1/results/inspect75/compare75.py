"""Make matched A/F/C/O/GT plates. Run with no arguments or with H05 123.

Requires board75.py, regions.json and the existing inspect69 archive in CH3_PROJECT.
The generated plates never substitute one seed or method for a missing run.
All red rectangles are pre-existing display annotations. They do not affect scores.
"""
import argparse
import re
from PIL import Image, ImageDraw
from board75 import (ARCH, ROOT, NAMES, NAVY, MUTED, BLUE, TEAL, RED, RULE,
                     FILL, LU, dash, digest, flatten, grid, read, text)

ARMS = {
    "A": ("无引导", "Zero123++", MUTED),
    "F": ("固定引导", "共享深度", BLUE),
    "C": ("几何对应", "不检查遮挡", "#644595"),
    "O": ("共视约束", "检查遮挡", TEAL),
    "GT": ("真实值", "仅供核对", MUTED),
}
# Freeze the magnified view for each input across every seed and all methods.
FOCUS = {
    "H05": (4, "头部背面"), "H01": (3, "头部背面"), "H14": (5, "头部背面"),
    "H13": (4, "头部背面"), "H04": (4, "头部背面"), "H15": (5, "头部背面"),
    "H19": (2, "头部背面"), "N24": (5, "齿尖与齿间空隙"), "N10": (5, "灯头间隙"),
    "X082": (5, "座板后沿"), "X162": (5, "腿和脚的连接"),
}
N, PITCH, LEFT, TOP = 320, 328, 500, 154
WIDTH = LEFT + 5 * PITCH + N + 24
BOTTOM = TOP + 4 * PITCH + N


def files(tag):
    return {a: ROOT / "runs" / f"{tag}-{a}" for a in ("C", "O")}


def ready(tag):
    return all((folder/f).is_file() for folder in files(tag).values() for f in ("rgb.png", "meta.json"))


def archived(oid, seed):
    tag = f"{oid}-{seed}"
    base, old = ARCH / "bases" / oid, ARCH / "runs" / tag
    ap = old / "A.png"
    if not ap.is_file():
        ap = ARCH.parent / "inspect66/runs" / tag / "A.png"
    ref, depth, gt = digest(base / "reference.png"), digest(base / "raw.png"), digest(base / "GT.png")
    images = {"A": ap, "F": old / "F.png", "GT": base / "GT.png"}
    for a in ("A", "F"):
        p = images[a]
        m = read(p.with_suffix(".json"))
        assert (m["arm"], m["seed"], m["steps"]) == (a, seed, 36), p
        assert m["rgb"] == digest(p) and m["reference"] == ref, p
        assert (m["depth"] == depth if a == "F" else not m.get("depth")), p
        if a == "F" and ("base" in m or "scale" in m):
            assert m.get("base", m.get("scale")) == .75 and m.get("delta", 0.) == 0, p
        if "input" in m:
            assert m["input"] == digest(base / "input.png"), p
        score = read(p.with_name(f"score_{a}.json"))
        assert score["seed"] == seed and score["arm"] == a and score["sha"] == m["rgb"], p
        assert score["gt"] == gt, p
    replay=ROOT/"records"/tag/"replay.png"
    if replay.exists():
        assert read(replay.with_name("result.json"))['rgb']==digest(images['F'])
        images['F']=replay
    return base, images, ref, depth


def load(oid, seed):
    tag = f"{oid}-{seed}"
    if not ready(tag):
        return None
    base, images, ref, depth = archived(oid, seed)
    for a, folder in files(tag).items():
        path = folder / "rgb.png"
        m = read(folder / "meta.json")
        expected = dict(id=oid, seed=seed, arm=a, rgb=digest(path), depth=depth, reference=ref,
                        steps=36, strength=.75)
        for k, v in expected.items():
            if m.get(k) != v:
                raise ValueError(f"{folder}: mismatched {k}")
        images[a] = path
    grids = {a: grid(images[a]) for a in ARMS}
    return flatten(base / "input.png"), grid(base / "raw.png"), grids


def regions(oid):
    boxes = read(ROOT / "regions.json").get(oid, {}).get("query", {})
    if not boxes and (ROOT / "labels.json").is_file():
        boxes = {str(x["view"]): x["roi"] for x in read(ROOT / "labels.json") if x["id"] == oid}
    result = {int(k): tuple(v) for k, v in boxes.items()}
    for view, (x, y, w, h) in result.items():
        assert 1 <= view <= 6 and 0 <= x < x + w <= 320 and 0 <= y < y + h <= 320
    return result


def plate(oid, seed, original, depths, grids):
    boxes = regions(oid)
    focus, part = FOCUS.get(oid, (None, "局部结构"))
    if focus not in boxes:
        focus = min(boxes, default=None)
    c = Image.new("RGB", (WIDTH, BOTTOM + (434 if focus else 25)), "white")
    d = ImageDraw.Draw(c)
    text(d, 26, 49, f"{NAMES.get(oid, '物体')}   /   {oid}", 40, NAVY, True, "lm")
    text(d, 505, 49, f"种子 {seed}", 29, BLUE, True, "lm")
    text(d, 760, 49, "Zero123++ v1.1    /    36 步    /    F、C、O 共用深度，强度均为 0.75", 26, MUTED, False, "lm")
    if boxes:
        dash(d, WIDTH - 465, 34, 43, 29)
        text(d, WIDTH - 28, 49, "红框标记同一局部观察区", 26, RED, False, "rm")
    else:
        text(d, WIDTH - 28, 49, "未预选局部观察区", 26, MUTED, False, "rm")
    d.line((24, 93, WIDTH - 24, 93), RULE, 2)
    text(d, 151, 124, "单图条件", 26, NAVY, True)
    text(d, 400, 124, "方法", 26, NAVY, True)
    for v in range(1, 7):
        text(d, LEFT + (v - 1)*PITCH + N//2, 124, f"V{v}", 29, RED if v in boxes else NAVY, True)
    d.line((292, TOP, 292, BOTTOM), RULE, 2)
    cy = (TOP + BOTTOM) // 2
    sy = cy - 385 if focus else cy - 130
    text(d, 151, sy-42, "输入原图", 27, NAVY, True)
    c.paste(original.resize((254, 254), LU), (24, sy))
    text(d, 151, sy + 295, "所有生成组共用", 23, MUTED)
    if focus:
        text(d, 151, cy + 64, f"V{focus}   TGS 深度", 26, NAVY, True)
        c.paste(depths[focus - 1].resize((254, 254), LU), (24, cy+108))
        x, y, w, h = [round(a * 254 / N) for a in boxes[focus]]
        dash(d, 24+x, cy+108+y, w, h)
        text(d, 151, cy+401, "F、C、O 共用", 23, MUTED)
    for r, (a, (name, desc, color)) in enumerate(ARMS.items()):
        y = TOP + PITCH*r
        if r:
            d.line((298, y-4, WIDTH-25, y-4), RULE, 2)
        text(d, 395, y+104, a, 47, color, True)
        text(d, 395, y+168, name, 27, color, True)
        text(d, 395, y+215, desc, 22, MUTED)
        for v, tile in enumerate(grids[a], 1):
            x = LEFT + (v - 1)*PITCH
            c.paste(tile, (x, y))
            if v in boxes:
                u, t, w, h = boxes[v]
                dash(d, x+u, y+t, w, h)
    if not focus:
        return c
    d.rounded_rectangle((24, BOTTOM+20, WIDTH-24, BOTTOM+412), 10, fill=FILL)
    text(d, 50, BOTTOM + 107, f"V{focus}   /   {part}", 32, NAVY, True, "lm")
    text(d, 50, BOTTOM + 170, "同一红框内的原图细节", 23, MUTED, False, "lm")
    text(d, 50, BOTTOM + 231, "请结合其他机位排除遮挡。", 23, MUTED, False, "lm")
    text(d, 50, BOTTOM + 273, "真值只用于核对。", 23, MUTED, False, "lm")
    u, t, w, h = boxes[focus]
    pitch = (WIDTH - LEFT - 24) / len(ARMS)
    zoom = min((pitch - 14) / w, 288 / h)
    size = round(w*zoom), round(h*zoom)
    for j, (a, (name, _, color)) in enumerate(ARMS.items()):
        x = round(LEFT + (j + .5) * pitch)
        text(d, x, BOTTOM + 58, f"{a}   {name}", 26, color, True)
        # Copy before drawing rectangles, using the same crop and scale in every arm.
        roi = grids[a][focus - 1].crop((u, t, u + w, t + h))
        c.paste(roi.resize(size, LU), (x - size[0]//2, BOTTOM + 241 - size[1]//2))
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?")
    parser.add_argument("seed", nargs="?", type=int)
    args = parser.parse_args()
    if args.id and not re.fullmatch(r"[A-Za-z0-9]+", args.id):
        parser.error("Invalid object ID")
    jobs = set()
    for folder in (ROOT / "runs").glob("*"):
        match = re.fullmatch(r"([A-Za-z0-9]+)-(\d+)-[CO]", folder.name)
        if match:
            oid, seed = match.groups()
            if (not args.id or oid == args.id) and (args.seed is None or int(seed) == args.seed):
                jobs.add((oid, int(seed)))
    if args.id and args.seed is not None:
        jobs.add((args.id, args.seed))
    done = 0
    for oid, seed in sorted(jobs):
        inputs = load(oid, seed)
        if inputs is None:
            continue
        img = plate(oid, seed, *inputs)
        dest = ROOT / "comparisons" / f"{oid}-{seed}.jpg"
        dest.parent.mkdir(exist_ok=True)
        temp = dest.with_suffix(".tmp")
        img.save(temp, format="JPEG", quality=96, subsampling=0, optimize=True)
        temp.replace(dest)
        print(dest, flush=True)
        done += 1
    print(f"{done} paired comparisons written. {len(jobs)-done} incomplete groups skipped.")


if __name__ == "__main__":
    main()
