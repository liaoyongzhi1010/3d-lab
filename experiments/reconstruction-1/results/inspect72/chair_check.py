"""Visual audit of chair X082, seed 42. Read original RGB PNGs, never JPEGs.

This color check only counts visible runs in the rendered chair. Neither
conditioning nor scoring of any other object uses these thresholds.
Run with python3 -B inspect72/chair_check.py after the P grid arrives.
"""
import csv

import numpy as np
from PIL import Image, ImageDraw
from show import BASE, ROOT, NAVY, GRAY, TEAL, label, load_grid

TAG = 'X082-42'
RUN = BASE / 'runs' / TAG
FILES = {
    'A': RUN / 'A.png',
    'F': RUN / 'F.png',
    'P': ROOT / 'runs' / TAG / 'P.png',
    'GT': BASE / 'bases' / 'X082' / 'GT.png',
}
NAMES = ('无引导', '固定深度引导', '完整几何校正', '真实值')
COLORS = (GRAY, '#245EAA', TEAL, NAVY)
YS = range(129, 138)
THRESHOLDS = (60, 80)
MIN_WIDTH = 4
CROP = (34, 48, 284, 218)
SCALE = 2
LEFT, TOP, STEP_X, STEP_Y = 152, 167, 510, 404
WIDTH, HEIGHT = LEFT + 4 * STEP_X + 16, TOP + 2 * STEP_Y + 224
RED = '#CA2036'


def runs_at(row, threshold):
    """Coordinates are zero-based; return foreground [first, last] inclusive."""
    m = row[:, 0].astype('i') - row[:, 1].astype('i') > threshold
    pairs = np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2)
    return [(int(x), int(stop-1)) for x, stop in pairs if stop - x >= MIN_WIDTH]


def check():
    rows, cells = [], {}
    for arm, path in FILES.items():
        tiles = load_grid(path, False)
        if tiles is None:
            raise FileNotFoundError(path)
        for view in (2, 5):
            im = tiles[view - 1]
            probes = {}
            for threshold in THRESHOLDS:
                for y in YS:
                    spans = runs_at(im[y], threshold)
                    probes[y, threshold] = spans
                    rows.append((TAG, arm, view, y, threshold, MIN_WIDTH, len(spans),
                                 '|'.join(f'{a}-{b}' for a, b in spans)))
            if len({len(v) for v in probes.values()}) != 1:
                raise ValueError(f'{arm} V{view} has ambiguous counts, inspect the raw grids.')
            cells[arm, view] = im, probes[131, 80]
    return rows, cells


def render(cells):
    page = Image.new('RGB', (WIDTH, HEIGHT), 'white')
    d = ImageDraw.Draw(page)
    label(d, 28, 51, '六柱椅背的跨视图对照', 47, NAVY, True)
    label(d, WIDTH-28, 52, 'X082    /    随机种子 42    /    两个机位等比例裁切', 29, GRAY, anchor='rm')
    d.line((26, 99, WIDTH-26, 99), '#CBD6E2', 2)
    x0, y0, x1, y1 = CROP
    w, h = (x1-x0)*SCALE, (y1-y0)*SCALE
    label(d, 72, TOP+STEP_Y*2+38, '段数差', 28, NAVY, True, 'mm')
    for j, view in enumerate((2, 5)):
        label(d, 73, TOP+j*STEP_Y+h//2, f'V{view}', 41, NAVY, True, 'mm')
    for col, arm in enumerate(FILES):
        x = LEFT + col*STEP_X
        label(d, x+w//2, 133, f'{arm}   {NAMES[col]}', 33, COLORS[col], True, 'mm')
        counts = []
        for j, view in enumerate((2, 5)):
            y = TOP + j*STEP_Y
            rgb, spans = cells[arm, view]
            counts.append(len(spans))
            part = Image.fromarray(rgb).crop(CROP).resize((w, h), Image.Resampling.LANCZOS)
            page.paste(part, (x, y))
            # The tick positions follow the measured runs, never a target count.
            cy = y + (131-y0)*SCALE + 1
            for cx in (x+5, x+w-18):
                d.line((cx, cy, cx+13, cy), '#FFDF8B', 4)
            for a, b in spans:
                cx = x + round(((a+b)/2-x0)*SCALE) + 1
                d.ellipse((cx-6, cy-6, cx+6, cy+6), fill='white', outline=NAVY, width=2)
            label(d, x+w//2, y+h+30, f'{len(spans)} 段', 33, NAVY, True, 'mm')
        delta = abs(counts[0] - counts[1])
        yy = TOP + STEP_Y*2
        d.rectangle((x, yy, x+w-1, yy+73), '#F1F5F9')
        label(d, x+w//2, yy+36, str(delta), 40, RED if delta else TEAL, True, 'mm')
    label(d, 27, HEIGHT-98, '白点标出同一横截线上的可见柱段。段数差取 V2 与 V5 计数之差的绝对值。仅用于本例的二维诊断，不代表三维柱数。', 27, NAVY)
    label(d, 27, HEIGHT-46, '在原图 320 × 320 像素中复核第 129–137 行（从 0 起算）。红绿通道差分别取大于 60 和大于 80，连续宽度至少 4 像素。每格 18 次计数均相同。', 24, GRAY)
    return page


if __name__ == '__main__':
    rows, cells = check()
    panel = render(cells)
    with (ROOT / 'chair_check.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('case_seed','arm','view','row_y_zero_based','R_minus_G_gt',
                         'min_width_px','count','x_intervals_zero_based_inclusive'))
        writer.writerows(rows)
    destination = ROOT / 'comparison' / 'chair-check.jpg'
    destination.parent.mkdir(exist_ok=True)
    panel.save(destination, quality=97, subsampling=0)
    print(destination, {arm: tuple(len(cells[arm,v][1]) for v in (2,5)) for arm in FILES})
