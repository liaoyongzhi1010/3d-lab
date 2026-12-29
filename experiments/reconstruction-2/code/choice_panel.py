"""Same-pose development panels. The hand-picked boxes never affect scoring."""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# Origins in the original 512 x 320 endpoint grid, reviewed on trust7 edges_a/b
# before the alternative generators ran. Every column uses the same 200 x 124 box.
FOCUS = {
    "102": ("白色楼梯", "左侧椅背与楼梯扶手", 0, 130),
    "123": ("厨房与楼梯", "右侧拱门与栏杆", 312, 96),
    "038": ("红木厨房", "右侧吊柜与柜门分缝", 312, 49),
    "030": ("木质旋梯", "左侧踏步与弧形扶手", 6, 71),
    "078": ("储物间", "左侧墙面与门框", 8, 24),
    "013": ("厨房与侧窗", "右侧窗框与吊灯", 312, 23),
}
TITLES = {
    "flash": "Flash3D",
    "view": "ViewCrafter 1024",
    "genrec": "GenRec",
    "gen3c": "GEN3C",
    "gt": "同机位实拍",
}
TOP, BOTTOM = 5, 315
INK, SUB, ACCENT, RED = "#172f45", "#486074", "#08685e", "#f52938"


def box(name):
    _, _, x, y = FOCUS[name]
    return (x, y, x + 200, y + 124)


@lru_cache(maxsize=10)
def font(size):
    return ImageFont.truetype(str(Path("cache/priqa/sc.ttf")), size)


def sheet(path, entries, methods):
    """Draw both overview and unmarked enlargement from uncompressed RGB arrays."""
    columns = [*methods, "gt"]
    single = len(entries) == 1
    w, gap, margin = (512 if single else 400), 12, 24
    h = round(w * (BOTTOM - TOP) / 512)
    zoom_h = round(w * 124 / 200)
    row_h = 48 + h + 8 + zoom_h + 16
    width = 2 * margin + (w + gap) * len(columns) - gap
    height = 104 + row_h * len(entries) + 50
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    def text(x, y, value, size=21, color=INK, anchor="lm"):
        draw.text((x, y), value, fill=color, font=font(size), anchor=anchor)

    text(margin, 29, "大视角新视图  /  结构细节对照", 26)
    text(width - margin, 30, "开发集  ·  共同视野 512 × 310", 19, SUB, "rm")
    for j, method in enumerate(columns):
        x = margin + (w + gap) * j
        is_gt = method == "gt"
        draw.rectangle((x, 60, x + w - 1, 103), fill="#e6f4f0" if is_gt else "#edf2f7")
        text(x + w // 2, 81, TITLES[method], 23, ACCENT if is_gt else INK, "mm")

    for i, (trial, frames) in enumerate(entries):
        name = trial["name"]
        title, focus, _, _ = FOCUS[name]
        y = 104 + i * row_h
        if i:
            draw.line((margin, y, width - margin, y), fill="#dce4eb", width=2)
        text(margin, y + 23, f"{name}    {title}   /   {trial['angle']:.1f}°", 21)
        text(width - margin, y + 23, focus, 20, SUB, "rm")
        left, top, right, bottom = box(name)
        assert 0 <= left < right <= 512 and TOP <= top < bottom <= BOTTOM
        y += 48
        for j, method in enumerate(columns):
            x = margin + j * (w + gap)
            src = Image.fromarray(frames[method])
            overview = src.crop((0, TOP, 512, BOTTOM)).resize((w, h), Image.Resampling.LANCZOS)
            detail = src.crop((left, top, right, bottom)).resize((w, zoom_h), Image.Resampling.BICUBIC)
            sheet.paste(overview, (x, y))
            sheet.paste(detail, (x, y + h + 8))
            rect = (x + round(left * w / 512), y + round((top - TOP) * h / (BOTTOM - TOP)),
                    x + round(right * w / 512) - 1, y + round((bottom - TOP) * h / (BOTTOM - TOP)) - 1)
            draw.rectangle(rect, outline=RED, width=3)

    text(margin, height - 25, "下排为同一红框的局部放大。指标按各区全部像素统计，实拍只用于离线核验。", 18, SUB)
    sheet.save(path, quality=96, subsampling=0)


def panels(out, entries, methods):
    if [t["name"] for t, _ in entries] != list(FOCUS):
        raise ValueError("Expected the six trust7 high scenes in their frozen order")
    for trial, frames in entries:
        sheet(out / (trial["name"] + ".jpg"), [(trial, frames)], methods)
    sheet(out / "panel_a.jpg", entries[:3], methods)
    sheet(out / "panel_b.jpg", entries[3:], methods)
