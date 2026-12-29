"""Render the matched six-view pilot from local images only.

python3 -B inspect72/compare_rgb.py                 # A/F, plus P if available
python3 -B inspect72/compare_rgb.py --arm U X082    # a single ablation
python3 -B inspect72/compare_rgb.py --runs cpu/runs --label 'CPU 复算' --out cpu/figures

The default joins the original A/F archive with inspect72/runs. --runs instead
requires all RGB grids under the selected <id>-<seed> directory. No baseline
or missing prediction is filled in from another run. --bases sets the folder
of <id>/input.png images. Only the display copy contains annotation overlays.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from show import BASE, ROOT, OLD, NAVY, GRAY, TEAL, PURPLE, input_image, label, load_grid

PILOT = ('H05', 'X214', 'X082', 'N10', 'X212', 'X162')
METHODS = {
    'A': ('无引导', 'Zero123++', GRAY),
    'F': ('固定引导', '原始 TGS', '#205DAB'),
    'P': ('完整校正', '筛选＋自适应', TEAL),
    'B': ('局部筛选', '固定上限', PURPLE),
    'U': ('视角自适应', '无局部筛选', PURPLE),
    'G': ('基础校正', '固定上限', PURPLE),
    'GT': ('真实值', '仅用于评价', GRAY),
}
N, STEP, LEFT, TOP = 320, 326, 452, 142
WIDTH = LEFT + 6 * STEP - (STEP - N) + 24


def marked_regions(x, y, prior):
    """One foreground-supported window per view, at most two views overall.

    Prefer pre-existing diagnostic regions when they show meaningful differences.
    Search all six views as a fallback. Overlays use neither GT nor method scores.
    """
    def foreground(a):
        border = np.concatenate((a[:, 0], a[:, -1], a[:, :, 0], a[:, :, -1]), axis=1)
        bg = np.median(border, axis=1)[:, None, None]
        return np.abs(a - bg).max(axis=-1) > 19

    mask1, mask2 = foreground(x), foreground(y)
    error = np.maximum(np.abs(x.astype('f') - y).mean(-1) - 7, 0)
    support = mask1 | mask2
    score = error * (1.0 + 0.75 * (mask1 ^ mask2)) * support
    w = 86
    integral = np.pad(score, ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2)
    windows = (integral[:, w:, w:] + integral[:, :-w, :-w]
               - integral[:, :-w, w:] - integral[:, w:, :-w])
    center = np.arange(N - w + 1) + w // 2
    for view, (l, t, width, height) in prior.items():
        # A mild bonus, never force a box if the part did not change.
        inside = ((center[None] >= l) & (center[None] <= l + width) &
                  (center[:, None] >= t) & (center[:, None] <= t + height))
        windows[int(view) - 1, inside] *= 1.6
    boxes = {}
    peak = windows.max((1, 2))
    for view in np.argsort(-peak, kind='stable')[:2]:
        top, left = np.unravel_index(windows[view].argmax(), windows[view].shape)
        area = score[view, top:top+w, left:left+w]
        if area.mean() < 0.5 or np.count_nonzero(area) < 70 or peak[view] < peak.max() * 0.18:
            continue
        cx = left + np.average(np.arange(w), weights=area.sum(0))
        cy = top + np.average(np.arange(w), weights=area.sum(1))
        l = int(np.clip(cx - w / 2, 4, N - w - 4))
        t = int(np.clip(cy - w / 2, 4, N - w - 4))
        r, b = l + w, t + w
        region = prior.get(str(view+1))
        if region:
            # Keep the affected structure visible as a whole when the changes
            # extend beyond the strongest local window (e.g. along a backrest).
            x0, y0, dx, dy = region
            roi = score[view, y0:y0+dy, x0:x0+dx]
            if (x0-10 <= cx <= x0+dx+10 and y0-10 <= cy <= y0+dy+10
                    and ((roi > 10).mean() > 0.20 or roi.sum() > 1.25 * area.sum())):
                l, t = min(l, x0), min(t, y0)
                r, b = max(r, x0+dx), max(b, y0+dy)
        boxes[view] = (l, t, r-l, b-t)
    return boxes


def dashed(d, x, y, w, h):
    for c, width in (('#FFF8F7', 5), ('#E61631', 3)):
        for u in range(x, x+w, 15):
            for v in (y, y+h):
                d.line((u, v, min(u + 9, x+w), v), c, width)
        for v in range(y, y+h, 15):
            for u in (x, x+w):
                d.line((u, v, u, min(v + 9, y+h)), c, width)


def sheet(item, source, grids, prior, provenance, focus=False):
    keys = list(grids)
    a, b = keys[-2:]
    boxes = ({int(j)-1:box for j,box in prior.items()} if focus
             else marked_regions(grids[a], grids[b], prior))
    bottom = TOP + len(keys) * STEP - (STEP - N)
    out = Image.new('RGB', (WIDTH, bottom + 24), 'white')
    d = ImageDraw.Draw(out)
    label(d, 25, 46, f"{item['label']}   /   {item['id']}", 40, NAVY, True)
    label(d, 537, 47, f"随机种子 {item['seed']}", 27, GRAY)
    if provenance:
        label(d, 879, 47, provenance, 26, GRAY)
    text = (f'红框标出 {a} 与 {b} 的局部差异，不代表修复成功' if boxes
            else f'{a} 与 {b} 未检测到足够明显的局部差异')
    if focus:
        text = '红框沿用实验前选定的结构区域'
    if boxes:
        dashed(d, WIDTH - (490 if focus else 650), 32, 48, 29)
    label(d, WIDTH - 26, 47, text, 26, GRAY, anchor='rm')
    d.line((24, 87, WIDTH - 24, 87), '#CEDBE4', 2)
    label(d, 143, 115, '输入原图', 26, NAVY, True, 'mm')
    label(d, 360, 115, '生成方法', 26, NAVY, True, 'mm')
    for j in range(6):
        label(d, LEFT + j * STEP + N//2, 115, f'V{j+1}', 26,
              '#C11B32' if j in boxes else NAVY, True, 'mm')
    mid = (TOP + bottom) // 2
    out.paste(source.resize((242, 242), Image.Resampling.LANCZOS), (22, mid-121))
    d.line((277, TOP, 277, bottom), '#E4EBEF', 2)
    for k, key in enumerate(keys):
        top = TOP + k * STEP
        method, note, color = METHODS[key]
        label(d, 363, top+110, key, 45, color, True, 'mm')
        label(d, 363, top+170, method, 27, color, True, 'mm')
        label(d, 363, top+214, note, 21, GRAY, False, 'mm')
        if k:
            d.line((292, top-3, LEFT-14, top-3), '#E4EBEF', 2)
        for j, tile in enumerate(grids[key]):
            left = LEFT + STEP*j
            out.paste(Image.fromarray(tile), (left, top))
            if j in boxes:
                x, y, width, height = boxes[j]
                dashed(d, left+x, top+y, width, height)
    return out


def validate(paths, item, base):
    """Verify paired references, steps, seeds and RGB hashes when supplied."""
    reference = base / 'reference.png'
    ref = sha256(reference.read_bytes()).hexdigest() if reference.is_file() else None
    noise = None
    for arm, image in paths.items():
        meta = image.with_suffix('.json')
        if not meta.is_file():
            continue
        row = json.loads(meta.read_text())
        if ref is None:
            ref = row.get('reference')
        if noise is None:
            noise = row.get('noise_sha256')
        for key, expected in (('seed', item['seed']), ('steps', 36), ('arm', arm),
                              ('reference', ref), ('noise_sha256', noise),
                              ('rgb', sha256(image.read_bytes()).hexdigest())):
            if key in row and row[key] != expected:
                raise ValueError(f'Unexpected {key} for {meta}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', nargs='*', help='object IDs, default to all six pilot cases')
    parser.add_argument('--arm', choices=('P','B','U','G'), default='P')
    parser.add_argument('--runs', type=Path, help='alternative matched RGB run root including A and F')
    parser.add_argument('--bases', type=Path, default=BASE / 'bases')
    parser.add_argument('--out', type=Path, default=ROOT / 'comparison')
    parser.add_argument('--label', default='', help='optional run provenance')
    parser.add_argument('--focus', action='store_true', help='show GT and pre-existing diagnostic regions')
    args = parser.parse_args()
    plan = {v['id']: v for v in json.loads((ROOT / 'plan.json').read_text())}
    roi = OLD.parent / 'inspect70/boxes.json'
    prior = json.loads(roi.read_text()) if roi.is_file() else {}
    for oid in args.ids or PILOT:
        item = plan[oid]
        tag = f"{oid}-{item['seed']}"
        af = (args.runs or BASE / 'runs') / tag
        current = (args.runs or ROOT / 'runs') / tag / f'{args.arm}.png'
        paths = {arm: af / f'{arm}.png' for arm in 'AF'}
        if not all(p.is_file() for p in paths.values()):
            print(f'{tag}: skipped, A/F pair incomplete in {af}')
            continue
        if current.is_file():
            paths[args.arm] = current
        base = args.bases / oid
        validate(paths, item, base)
        source = input_image(base / 'input.png')
        grids = {k: load_grid(p, False) for k, p in paths.items()}
        if args.focus:
            if args.arm not in grids:
                continue
            assert prior.get(oid)
            grids['GT'] = load_grid(base/'GT.png',False)
        figure = sheet(item, source, grids, prior.get(oid, {}), args.label, args.focus)
        path = args.out / f"{tag}-{''.join(grids)}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.save(path, quality=96, subsampling=0)
        print(path)


if __name__ == '__main__':
    main()
