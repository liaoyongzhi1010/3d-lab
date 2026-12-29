"""Matched visual details for the third-chapter A/F experiment.

Run python -B inspect77/details77.py after the corresponding field and GT files
arrive. Images are taken from the verified original PNGs, not the annotated JPGs.
All positions below are for display only, chosen after examining the full plates.
"""
from dataclasses import dataclass

from PIL import Image, ImageDraw

from plate77 import (ANGLES, BG, BLUE, COOL, GEN, INK, LINE, PALE, ROOT, SLATE,
                     TEAL, TILE, check, dash, digest, files, font, label, name,
                     read, rows, six)


@dataclass(frozen=True)
class Example:
    tag: str
    title: str
    kind: str
    # Camera, x, y, width of each square. Shared by A, F and GT, per camera.
    crops: tuple
    finding: str
    limit: str


EXAMPLES = (
    Example("X214-123", "马的后腿在侧视图中缩成短突起", "姿态改善",
            (("V1", 56, 117, 130), ("V2", 11, 87, 145),
             ("N1", 17, 96, 145), ("N2", 159, 90, 145)),
            "A 的 V1 可见向下伸出的后腿，转到 V2 时只剩短突起。F 的后腿在两个视角都向下延伸，N1 和 N2 也保留了这一轮廓。",
            "观察后腿末端相对腹部的位置，不根据侧视时重叠的腿推断数量。F 仍未还原 GT 中前后错开的步态。"),
    Example("H14-42", "悬空的手与躯干重新连上", "连接改善",
            (("V2", 162, 64, 123), ("V4", 27, 63, 129),
             ("N1", 158, 68, 136), ("N4", 38, 86, 133)),
            "A 的 V2 和 V4 中，手与躯干之间露出灰色背景。F 补出了红色手臂，重建后从 N1 和 N4 看，手臂也与躯干相连。",
            "两个方向都能看到断口，支持判断结构断裂。由于 A 多个视角都断开，此例不单独证明六视图互相矛盾。"),
    Example("H05-42", "手臂从脸侧移回肩膀附近", "姿态改善",
            (("V2", 98, 37, 176), ("V5", 47, 34, 181),
             ("N1", 90, 21, 195), ("N2", 42, 43, 173)),
            "A 的 V2 中红色部分贴着脸，肩旁的手臂向下垂，V5 也看不到 GT 的举臂轮廓。F 的举臂在正背两侧和重建中都更明显。",
            "依据肩、肘和手的相对位置判断姿态。F 的手与头部仍有粘连，不能据此认定手臂细节已完整恢复。"),
    Example("X211-123", "机尾从向两边分叉变为居中", "轮廓改善",
            (("V2", 79, 37, 201), ("V5", 75, 62, 152),
             ("N1", 80, 63, 214), ("N6", 147, 78, 169)),
            "A 在 V2 和 V5 都生成了向两侧翘起的尾翼，N1 仍可见分叉。F 的垂直尾翼更接近 GT 的居中布局。",
            "A 对错误的尾翼形状已有一定的一致性。F 仍未还原 GT 的水平尾翼和机翼图案，此例仅说明轮廓改善。"),
    Example("X216-42", "剪刀柄出现局部镂空", "部分改善",
            (("V1", 129, 103, 150), ("V3", 35, 91, 152),
             ("N3", 60, 105, 142), ("N4", 43, 96, 151)),
            "A 的红色手柄像实心直杆，F 的 V1 和 V3 出现细长的开口。换到 N3 和 N4，开口仍可辨认，但轮廓偏窄。",
            "两个生成视角的 GT 均清楚显示指环。F 仍未恢复 GT 的双环结构，此例展示局部形态变化，不按完整修复计。"),
    Example("H01-42", "背面也出现了眼睛", "前后混淆",
            (("V1", 95, 39, 122), ("V4", 96, 44, 122),
             ("N6", 91, 39, 125), ("N4", 92, 43, 125)),
            "V1 和 V4 的方位角相差 180°，F 在两侧都生成了眼睛。A 和 GT 的 V4 没有眼睛。重建后的背面 N4 仍有眼睛状暗斑。",
            "用举起的手臂和 GT 确认前后方向。即使整组六图的 MEt3R 和 LPIPS 都降低，这个局部的朝向错误仍然成立。"),
    Example("H14-123", "同一玩偶换种子后出现背面暗斑", "前后混淆",
            (("V2", 100, 44, 121), ("V4", 104, 45, 121),
             ("N1", 95, 38, 132), ("N2", 79, 26, 141)),
            "种子 123 下，A 的手臂已经连贯。F 在 V4 头部背面生成方形暗斑，N2 也出现了与正面眼睛相似的图案。",
            "与种子 42 的同一输入对照，手臂连接的改善不能外推到每次采样。此例还显示轮廓接近时，前后外观仍可能混淆。"),
    Example("N24-42", "齿尖之间多出一根横杆", "错误连接",
            (("V2", 76, 27, 170), ("V5", 76, 24, 181),
             ("N1", 65, 23, 194), ("N2", 67, 26, 189)),
            "A 的 V2 和 V5 齿尖敞开，F 在齿尖之间生成了横杆。N1 和 N2 也能看到这根横杆，而对应机位的 GT 均为开口。",
            "这里比较连接关系。即使不同方向给出相似的轮廓，也可能一致地保留同一处错误。"),
)

OUT = ROOT / "details"
MARGIN, LEFT, STEP, GAP = 28, 286, 668, 8
PAIR = TILE * 2 + GAP
WIDTH = LEFT + STEP * 2 + PAIR + MARGIN
TOP, STRIDE, DIVIDER = 292, TILE + 10, 27
FOOTER = TOP + STRIDE * 4 + DIVIDER + 12
HEIGHT = FOOTER + 132
METHODS = (
    ("A", "无引导", BLUE, COOL),
    ("F", "固定深度引导", TEAL, PALE),
    ("GT", "真实值", SLATE, BG),
)


def load_example(row, tag):
    paths = files(tag, row)
    check(paths, row)
    meta = read(paths["novel_gt"].with_name("meta.json"))
    assert meta["id"] == row["id"] and meta["source_verified"]
    assert meta["input"] == row["input"] and meta["gt"] == row["gt"]
    assert [tuple(a) for a in meta["angles"]] == ANGLES
    assert meta["rgb"] == digest(paths["novel_gt"])
    originals = {}
    for arm, _, _, _ in METHODS:
        generation, field = ("gt", "novel_gt") if arm == "GT" else ("sha_" + arm, arm)
        if arm != "GT":
            assert paths[arm+"-field"].is_file()
        originals[arm] = {"V": list(six(paths[generation])), "N": list(six(paths[field], True))}
    with Image.open(paths["input"]) as src:
        reference = src.convert("RGBA")
    return reference, originals, meta["asset"]["source"]


def header(img, d, ex, row, reference):
    label(d, MARGIN, 53, name(row) + "   /   " + ex.title, 43, INK, True, "lm")
    label(d, WIDTH-MARGIN, 53, f'{row["id"]}     ·     种子 {row["seed"]}     ·     {ex.kind}',
          31, SLATE, False, "rm")
    d.line((MARGIN, 101, WIDTH-MARGIN, 101), LINE, 2)
    d.rectangle((MARGIN, 114, LEFT-19, TOP-11), fill=BG)
    ref = reference.resize((137, 137), Image.Resampling.LANCZOS)
    img.paste(ref, ((LEFT+MARGIN-19-137)//2, 112), ref.getchannel("A"))
    label(d, (LEFT+MARGIN-19)//2, TOP-35, "输入原图", 25, INK, True)
    for i, (arm, title, color, fill) in enumerate(METHODS):
        x = LEFT + i*STEP
        d.rectangle((x, 114, x+PAIR-1, TOP-11), fill=fill)
        label(d, x+PAIR//2, 166, f"{arm}    {title}", 37, color, True)
        label(d, x+160, 244, "完整视图", 28, SLATE)
        label(d, x+PAIR-160, 244, "红框放大", 28, SLATE)
        d.line((x+PAIR//2, 224, x+PAIR//2, 264), LINE, 2)


def draw_pair(img, d, tile, x, y, u, v, size):
    assert tile.size == (TILE, TILE)
    assert 0 < u < u+size < TILE and 0 < v < v+size < TILE
    # Crop before adding any markings. No view-dependent centering or alignment.
    enlarged = tile.crop((u, v, u+size, v+size)).resize(tile.size, Image.Resampling.BICUBIC)
    img.paste(tile, (x, y))
    img.paste(enlarged, (x+TILE+GAP, y))
    dash(d, x+u, y+v, size, size)


def render(ex, row):
    reference, originals, source = load_example(row, ex.tag)
    img = Image.new("RGB", (WIDTH, HEIGHT), "white")
    d = ImageDraw.Draw(img)
    header(img, d, ex, row, reference)
    for j, (camera, u, v, size) in enumerate(ex.crops):
        kind, number = camera[0], int(camera[1:])-1
        novel = kind == "N"
        assert novel == (j >= 2)
        title, color, fill = ("3DGS 渲染", TEAL, PALE) if novel else ("生成视图", BLUE, COOL)
        az, el = (ANGLES if novel else GEN)[number]
        y = TOP + STRIDE*j + (DIVIDER if novel else 0)
        if j == 2:
            d.line((MARGIN, y-19, WIDTH-MARGIN, y-19), LINE, 2)
        d.rectangle((MARGIN, y, LEFT-19, y+TILE-1), fill=fill)
        center = (MARGIN+LEFT-19)//2
        label(d, center, y+59, title, 30, color, True)
        label(d, center, y+126, camera, 47, color, True)
        label(d, center, y+193, f"{az}°  /  {el}°", 27, SLATE)
        label(d, center, y+265, f"放大 {TILE/size:.2f} 倍", 25, SLATE)
        for i, (arm, _, _, _) in enumerate(METHODS):
            draw_pair(img, d, originals[arm][kind][number], LEFT+i*STEP, y, u, v, size)
    d.line((MARGIN, FOOTER, WIDTH-MARGIN, FOOTER), LINE, 2)
    for k, text in enumerate([ex.finding, ex.limit]):
        style = 29 if k == 0 else 26
        assert d.textlength(text, font=font(style)) <= WIDTH-2*MARGIN, text
        label(d, MARGIN, FOOTER+39+52*k, text, style, INK if k == 0 else SLATE, False, "lm")
    return img, source


def main():
    plan = rows()
    OUT.mkdir(exist_ok=True)
    notes = [
        "# 生成结构与新机位重建的局部对照", "",
        "这些案例根据可读性人工选取，包含改善和失败，仅用于解释局部现象。整体效果应以全体配对统计为准。",
        "A 为无引导，F 使用同一输入、同一种子和固定强度 0.75 的 TGS 深度引导。GT 仅用于评估。",
        "V 表示生成视图，N 表示 FreeSplatter-O 重建后的新机位。角度依次为方位角和仰角。"
        "每一行的 A、F 和 GT 采用相同像素窗口。不同机位分别选框，无跨相机像素对齐假设。",
        "红框仅作观察提示。放大图直接取自原始 PNG，采用双三次插值。下方窗口按左上角 x、y 和边长记录，单位为像素。", "",
    ]
    for ex in EXAMPLES:
        row = plan[ex.tag]
        img, source = render(ex, row)
        dest = OUT / f"{ex.tag}.png"
        tmp = dest.with_suffix(".tmp")
        img.save(tmp, format="PNG", dpi=(300, 300))
        tmp.replace(dest)
        print(dest, flush=True)
        scores = "，".join(f"{m} 从 {float(row[k+'_A']):.5f} 变为 {float(row[k+'_F']):.5f}"
                          for k, m in [("met3r", "MEt3R"), ("lpips", "LPIPS")])
        regions = "，".join(f"{cam} ({x}, {y}, {w})" for cam, x, y, w in ex.crops)
        notes += [
            f"## {name(row)} {ex.tag} · {ex.kind}", "",
            f"[局部对照图]({dest.name}) · [完整六视图和新机位](../plates/{ex.tag}.jpg) · 数据来源 `{source}`",
            "", ex.finding, "", ex.limit, "",
            f"生成阶段的整组分数为 {scores}。两个指标越低越好，分数未在红框内单独计算。", "",
            f"观察窗口为 {regions}。", "",
        ]
    (OUT/"notes.md").write_text("\n".join(notes), encoding="utf-8")


if __name__ == "__main__":
    main()
