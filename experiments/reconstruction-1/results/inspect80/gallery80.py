"""Chapter 3. Lossless figures + offline viewer of the fixed-depth reconstruction experiment.

Run with Pillow. Examples:
  python gallery80.py H14-2026 --preview   # allow an upstream + baseline-only preview
  python gallery80.py                      # all pairs with at least one new render set
  python gallery80.py --strict             # require both backends for all 78 pairs

CH3_BASELINE defaults to ../inspect77, CH3_ARCHIVE to ../inspect69/archive.
Optional boxes.json: {"H14-2026": {"N3": [[x0,y0,x1,y1]], "V5": [[...]]}}.
Use fs:N3, geo:N3, splat:N3, gt:N3 for independent per-row coordinates.
Every box uses inclusive integer pixels within the original 320 by 320 tile.
Copy plates/ and index.html together for offline viewing.
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.getenv("CH3_PROJECT", str(ROOT.parent)))
BASE = Path(os.getenv("CH3_BASELINE", str(PROJECT / "inspect77")))
ARCHIVE = Path(os.getenv("CH3_ARCHIVE", os.getenv("CH3_SOURCES", str(PROJECT / "inspect69/archive"))))
FONT = os.getenv("CJK_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
GEN = [[30, 30], [90, -20], [150, 30], [210, -20], [270, 30], [330, -20]]
NOVEL = [[90, 0], [270, 0], [115, 12], [190, 15], [305, 0], [40, 0]]
ROWS = ("fs", "geo", "splat", "gt")
NAMES = ["FreeSplatter-O", "GeoLRM", "SplatAnything", "GT"]
DETAIL = ["自估机位", "给定生成机位", "给定生成机位", "新机位真值"]
T = 320
X = [390 + j * (T + 7) for j in range(6)]
Y = [158, 594, 921, 1248, 1575]
W, H = X[-1] + T + 25, Y[-1] + T + 80
INK, SUB, LINE, TEAL = "#122f44", "#496378", "#cfdfe5", "#006b64"


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def subjects():
    with (BASE / "stage-objects.csv").open(encoding="utf-8-sig", newline="") as f:
        labels = {d["id"]: d["label"] for d in csv.DictReader(f)}
    labels["H19"] = "反向举臂玩偶"
    subjects = {}
    check(digest(BASE / "plan.json") == "4497c7d5bf7a76ddcf2c4956b8ed3eb4cf5bf2846db60d1ca4980b8ef98c04b4", "Unexpected baseline plan")
    for entry in read(BASE / "plan.json"):
        key = f"{entry['id']}-{entry['seed']}"
        check(re.fullmatch(r"[A-Z][0-9]+-[0-9]+", key) and key not in subjects, key)
        subjects[key] = (entry, labels[entry["id"]])
    check(len(subjects) == 78 and len(labels) == 26, "Expected original 26 subjects × 3 seeds")
    return subjects


def load_boxes(path, keys):
    bs = read(path) if path.is_file() else {}
    check(isinstance(bs, dict) and set(bs) <= set(keys), path)
    for key, locs in bs.items():
        for view, rectangles in locs.items():
            check(re.fullmatch(r"(?:(?:geo:|fs:|gt:|splat:)?N|V)[1-6]", view), (key, view))
            for x0, y0, x1, y1 in rectangles:
                check(all(type(n) is int for n in (x0, y0, x1, y1)) and
                      0 <= x0 < x1 < T and 0 <= y0 < y1 < T, (key, view))
    return bs


def inputs(key, entry, label, box, preview=False, strict=False):
    oid = entry["id"]
    files = {}
    ready = {}
    for backend in ("geo", "splat"):
        views = [ROOT/backend/key/f"N{i}.png" for i in range(1, 7)]
        ready[backend] = all(p.is_file() for p in views)
        if strict:
            check(ready[backend], f"Missing views for {backend}/{key}")
        if ready[backend]:
            files.update({f"{backend}{j+1}": p for j, p in enumerate(views)})
    if not preview and not any(ready.values()):
        return None
    fs_root, gt_root = BASE / "fields" / key, BASE / "gt" / oid
    fs, gt = read(fs_root / "F-field.json"), read(gt_root / "meta.json")
    check(fs["arm"] == "F" and fs["source"] == entry["F"][1] and
          fs["angles"] == NOVEL == gt["angles"] and gt["source_verified"] and
          gt["id"] == oid and gt["verified_standard_views"] == 6, key)
    files.update(ref=ARCHIVE/"inspect65"/"bases"/oid/"input.png",
                 v=ARCHIVE/entry["F"][0], fs=fs_root/"F-field.png", gt=gt_root/"novel.png")
    hashes = {k: digest(v) for k, v in files.items()}
    for item, expected in dict(ref=gt["input"], v=entry["F"][1], fs=fs["render"], gt=gt["rgb"]).items():
        check(hashes[item] == expected, files[item])
    for backend in ("geo", "splat"):
        marker = ROOT / backend / key / "record.json"
        if ready[backend] and (strict or marker.is_file()):
            record = read(marker)
            check(record["id"] == oid and int(record["seed"]) == int(entry["seed"]) and
                  record["model"] == backend and record["source"] == hashes["v"] and
                  record["mask"] == digest(fs_root / "F-masks.png") and
                  record["angles"] == NOVEL and
                  record["render"] == [hashes[f"{backend}{i}"] for i in range(1, 7)], marker)
    meta = dict(key=key, oid=oid, label=label, seed=int(entry["seed"]), ready=ready,
                source="扫描" if gt["asset"]["source"] == "GSO" else "合成",
                boxes=box, sha256=hashes, script=digest(Path(__file__)), font=FONT)
    return files, meta


@lru_cache(None)
def font(size, bold):
    try:
        return ImageFont.truetype(FONT, size, index=int(bold))
    except OSError:
        return ImageFont.truetype(FONT, size)


def open_rgb(path, size):
    with Image.open(path) as im:
        check(im.mode == "RGB" and im.size == size, (path, im.mode, im.size))
        return im.copy()


def plate(files, m):
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)

    def label(x, y, text, size=25, ink=INK, anchor="mm", bold=False):
        d.text((x, y), text, fill=ink, font=font(size, bold), anchor=anchor,
               stroke_width=int(bold), stroke_fill=ink)

    def tile(rgb, row, col):
        x, y = X[col], Y[row]
        im.paste(rgb, (x, y))
        b = m["boxes"]
        view = ("V" if row == 0 else "N") + str(col + 1)
        boxes = b.get(view, []) + (b.get(ROWS[row-1]+":"+view, []) if row else [])
        for x0, y0, x1, y1 in boxes:
            d.rectangle((x+x0, y+y0, x+x1, y+y1), outline="white", width=5)
            d.rectangle((x+x0, y+y0, x+x1, y+y1), outline="#e31427", width=4)

    label(25, 43, m["label"] + "    /    " + m["oid"], 42, anchor="lm", bold=True)
    label(W-25, 43, f"{m['source']}物体     ·     种子 {m['seed']}     ·     固定深度引导  0.75", 30, TEAL, "rm", True)
    d.line((25, 87, W-25, 87), fill=LINE, width=2)
    label(25, 124, "Zero123++ v1.1", 30, INK, "lm", True)
    d.rounded_rectangle((25, Y[0], X[0]-10, Y[0]+T-1), 11, fill="#edf3f6")
    label(202, Y[0]+32, "单张输入原图", 24, SUB, bold=True)
    with Image.open(files["ref"]) as src:
        src = src.convert("RGBA")
        src.thumbnail((244, 244), Image.Resampling.LANCZOS)
        im.paste(src, (202-src.width//2, Y[0]+178-src.height//2), src.getchannel("A"))
    generated = open_rgb(files["v"], (2*T, 3*T))
    for i, (az, el) in enumerate(GEN):
        label(X[i]+160, 124, f"V{i+1}      {az}° / {el}°", 25, SUB, bold=True)
        x, y = i % 2 * T, i // 2 * T
        tile(generated.crop((x, y, x+T, y+T)), 0, i)
    label(25, 523, "最终 3DGS 的新机位渲染", 34, INK, "lm", True)
    label(W-25, 523, "各重建器共用上方六张图与前景掩码。下方按列比较同一新机位。", 25, SUB, "rm")
    for i, (az, el) in enumerate(NOVEL):
        label(X[i]+160, 564, f"N{i+1}      {az}° / {el}°", 25, SUB, bold=True)
    for r, method in enumerate(ROWS):
        y = Y[r+1]
        ready = m["ready"].get(method, True)
        bg = ["#eaf1ff", "#e8f6f1", "#f1edfb", "#eef2f5"][r]
        fg = ["#244e99", TEAL, "#634397", SUB][r]
        d.rounded_rectangle((25, y, X[0]-10, y+T-1), 11, fill=bg if ready else "#f4f6f7")
        label(202, y+132, NAMES[r], 35, fg if ready else SUB, bold=True)
        label(202, y+191, DETAIL[r], 26, SUB)
        if not ready:
            d.rounded_rectangle((X[0], y, W-25, y+T-1), 10, fill="#f8fafb", outline=LINE, width=2)
            label((X[0]+W-25)//2, y+160, NAMES[r]+"   ·   本组未收齐六个新机位", 32, SUB)
            continue
        strip = open_rgb(files[method], (6*T, T)) if method in ("fs", "gt") else None
        for i in range(6):
            rgb = strip.crop((i*T, 0, (i+1)*T, T)) if strip else open_rgb(files[method+str(i+1)], (T, T))
            tile(rgb, r+1, i)
    label(25, H-40, "V 与 N 的角度均按方位角 / 仰角标注。GT 仅用于评估。", 24, SUB, "lm")
    if m["boxes"]:
        label(W-25, H-40, "红框标出人工选定的观察区域", 24, "#b91d32", "rm")
    else:
        label(W-25, H-40, "每格 320 × 320 像素", 23, SUB, "rm")
    return im


def write_plate(files, meta, dest, force):
    if dest.is_file() and not force:
        try:
            with Image.open(dest) as im:
                if im.size == (W, H) and json.loads(im.info["meta80"]) == meta:
                    return
        except (KeyError, ValueError, OSError):
            pass
    info = PngImagePlugin.PngInfo()
    info.add_itxt("meta80", json.dumps(meta, ensure_ascii=False))
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        plate(files, meta).save(tmp, format="PNG", pnginfo=info, compress_level=4)
    Path(tmp.name).replace(dest)


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同一组六视图的 3DGS 重建对照</title>
<style>
*{box-sizing:border-box}body{font:15px/1.55 system-ui,sans-serif;color:#122f44;background:#eff4f6;margin:0}
main{max-width:1520px;margin:auto;padding:16px}header,nav,.bar{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
header{justify-content:space-between}h1{font-size:clamp(20px,2vw,28px);margin:0}small,#status{color:#496378}
nav{position:sticky;top:0;z-index:1;background:#eff4f6ed;backdrop-filter:blur(10px);padding:12px 0}
button,a,select{appearance:auto;padding:6px 11px;font:inherit;color:inherit;border:1px solid #c6d6de;border-radius:7px;background:white;text-decoration:none}
button,a,select{cursor:pointer}button:hover,a:hover,select:hover{border-color:#006b64}button[aria-pressed=true]{color:white;background:#006b64;border-color:#006b64}
.frame{background:white;border:1px solid #d1dee4;border-radius:10px;overflow:hidden}
#plate{width:100%;height:auto;display:block}.bar{padding:13px 0}.bar button{font-size:14px}
#zoom{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:12px}
figure{margin:0;min-width:0;text-align:center;color:#122f44;border-radius:8px;overflow:hidden;background:white}
canvas{display:block;width:100%;height:auto}figcaption{padding:8px;overflow-wrap:anywhere}
[hidden]{display:none!important}a{color:#006b64}#status{margin-left:auto}
@media(max-width:740px){main{padding:8px}#zoom{grid-template-columns:repeat(2,1fr)}#status{margin-left:0}nav{position:static}}
</style>
<main>
<header><h1>同一组六视图的 3DGS 重建对照</h1><span id="summary"></span></header>
<div class="bar"><a href="comparison.png">红框对照</a>　<a href="detail.png">局部对照</a>　<a href="limitations.png">失败案例</a>　<a href="by-object.png">26 件物体的指标</a></div>
<div class="bar"><strong>3DGS 同步旋转</strong>　<a href="turn/X210-42.html">玩具小桌</a>　<a href="turn/N04-42.html">五柱长椅</a>　<a href="turn/H05-42.html">举手玩偶</a>　<a href="turn/X212-42.html">双头龙玩具</a></div>
<nav><button id="prev" title="键盘左键">←</button>
<select id="object" aria-label="物体"></select><select id="seed" aria-label="随机种子"></select>
<button id="next" title="键盘右键">→</button>
<span id="status" role="status"></span><a id="raw" target="_blank" rel="noopener">打开原图</a></nav>
<div class="bar" id="angles"><strong>单机位放大</strong></div>
<div id="zoom" hidden></div>
<div class="frame"><img id="plate" alt=""></div>
<p>上排 V1–V6 是 Zero123++ v1.1 固定深度引导生成的视图。下排 N1–N6 使用不同机位，按同一列查看三种重建器与真值。可用键盘左右键切换样本。</p>
<noscript>启用 JavaScript 可切换物体，也可直接打开 plates 文件夹。</noscript>
</main>
<script>
const data=__DATA__, rows=data.rows, $=id=>document.getElementById(id);
const ids=[...new Set(rows.map(r=>r.oid))], obj=$('object'),seed=$('seed'),pic=$('plate');
let current=0, view=0;
$('summary').textContent=ids.length+' 个物体 · '+rows.length+' 组 · '+rows.filter(r=>r.ready.geo&&r.ready.splat).length+' 组齐全';
for(const id of ids){const r=rows.find(r=>r.oid===id);obj.add(new Option(id+' · '+r.label+' · '+r.source,id));}
function zoom(){
  for(const b of $('angles').querySelectorAll('button')) b.setAttribute('aria-pressed',Number(b.value)===view);
  const area=$('zoom');area.hidden=true;area.replaceChildren();
  if(!view||!pic.complete||!pic.naturalWidth)return;
  const r=rows[current];
  for(let i=0;i<4;i++){
    const fig=document.createElement('figure'),cap=document.createElement('figcaption');
    cap.textContent=data.names[i]+' · N'+view;fig.append(cap);
    if((i===1&&!r.ready.geo)||(i===2&&!r.ready.splat))fig.append('尚未收齐');
    else{
      const c=document.createElement('canvas');c.height=c.width=320;
      c.getContext('2d').drawImage(pic,data.x[view-1],data.y[i+1],320,320,0,0,320,320);
      fig.append(c);
    }
    area.append(fig);
  }
  area.hidden=false;
}
for(let i=0;i<=6;i++){
  const b=document.createElement('button');b.value=i;b.textContent=i?'N'+i:'整图';
  b.onclick=()=>{view=i;zoom()};$('angles').append(b);
}
function show(idx){
  current=(idx+rows.length)%rows.length;
  const r=rows[current],url='plates/'+r.key+'.png';
  obj.value=r.oid;seed.replaceChildren();
  for(const s of rows.filter(v=>v.oid===r.oid))seed.add(new Option('种子 '+s.seed,s.seed));
  seed.value=r.seed;
  $('status').textContent=(current+1)+' / '+rows.length+((r.ready.geo&&r.ready.splat)?'':' · 部分结果')+(r.marked?' · 有红框':'');
  $('raw').href=url;pic.alt=r.label+' '+r.key+' 六机位重建对照';pic.src=url;zoom();
  if(location.hash!=='#'+r.key)location.replace('#'+r.key);
}
pic.onload=zoom;pic.onerror=()=>{$('status').textContent='无法读取图片，请检查 plates 文件夹'};
$('prev').onclick=()=>show(current-1);$('next').onclick=()=>show(current+1);
obj.onchange=()=>{const i=rows.findIndex(r=>r.oid===obj.value&&r.seed==seed.value);show(i<0?rows.findIndex(r=>r.oid===obj.value):i)};
seed.onchange=()=>show(rows.findIndex(r=>r.oid===obj.value&&r.seed==seed.value));
document.onkeydown=e=>{if(e.target.tagName==='SELECT'||e.altKey||e.metaKey||e.ctrlKey)return;
 if(e.key==='ArrowLeft')show(current-1);if(e.key==='ArrowRight')show(current+1)};
function fromHash(){const i=rows.findIndex(r=>r.key===location.hash.slice(1));if(i!==current||!pic.src)show(Math.max(i,0))}
window.onhashchange=fromHash;fromHash();
</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="*")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    available = subjects()
    boxes = load_boxes(ROOT/"boxes.json", available)
    keys = set(args.keys or available)
    check(keys <= set(available), keys-set(available))
    dest = args.out/"plates"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, (entry, label) in available.items():
        path = dest/f"{key}.png"
        if key not in keys and not path.is_file():
            continue
        src = inputs(key, entry, label, boxes.get(key, {}), args.preview, args.strict and key in keys)
        if not src:
            continue
        files, meta = src
        write_plate(files, meta, path, args.force and key in keys)
        r = {k: meta[k] for k in ("oid", "seed", "key", "label", "source", "ready")}
        r["marked"] = bool(meta["boxes"])
        rows.append(r)
    if not rows:
        print("No figure ready. Pass --preview to show upstream and FreeSplatter-O only.")
        return
    rows.sort(key=lambda r:(r["oid"], r["seed"]))
    data = dict(rows=rows, names=NAMES, x=X, y=Y)
    page = PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))
    with NamedTemporaryFile(dir=args.out, mode="w", encoding="utf-8", delete=False) as f:
        f.write(page)
    Path(f.name).replace(args.out/"index.html")
    print(f"{len(rows)} plates, {sum(all(r['ready'].values()) for r in rows)} complete pairs, {sum(r['marked'] for r in rows)} marked")


if __name__ == "__main__":
    main()
