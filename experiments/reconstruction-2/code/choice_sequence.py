"""CPU-only, standalone playback at eight common requested cameras. No evaluation.

From the chapter root after source env.sh:
    python code/ch4/code/choice_sequence.py [--gen3c] [--check]
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2 as cv
import numpy as np
from PIL import Image, features
from choice_panel import FOCUS, TOP, BOTTOM, TITLES

cv.setNumThreads(2)
RESULTS = Path(os.environ["R"]) / "results"
BASE = RESULTS / "choice8"
INDEX = np.array([0, 3, 7, 10, 14, 17, 21, 24])
COMMON = np.zeros((320, 512), bool)
COMMON[TOP:BOTTOM] = True
WEBP = features.check("webp")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-6, equal_nan=False)


def prepare(row, extra, full):
    """Check locks and transforms before loading the sequence images."""
    key, name = row["scene"], f"{row['n']:03d}"
    hq = (BASE / "extra" if extra else RESULTS) / "hq25" / key
    pre = (BASE / "extra" if extra else RESULTS / "trust7") / "preflight" / name
    rec = BASE / name / "genrec"
    cfg, clip = read(hq / "condition.json"), read(hq / "video/complete.json")
    gen = read(rec / "complete.json")
    assert cfg["scene"] == clip["k"] == gen["scene"] == key and gen["name"] == name
    assert cfg["pose_sha"] == clip["pose"] == gen["input_pose_sha"] == sha(hq / "poses.npz")
    assert cfg["source_sha"] == sha(hq / "source.png")
    assert gen["source_only"] and gen["source_sha"] == sha(pre / "source.png")
    assert gen["output"] == sha(rec / "final.png")
    assert cfg["input_hash"] == clip["inputs"] and clip["frames"] == 25
    assert cfg["seed"] == clip["seed"] == gen["seed"] == 123
    with np.load(hq / "poses.npz") as p, np.load(pre / "calibration.npz") as c, np.load(rec / "poses.npz") as g:
        T, K, high = p["T"][INDEX], p["center"][INDEX], p["K"][INDEX]
        same(T[0], np.eye(4))
        same(T[-1], row["T"])
        same(K[-1], row["K"])
        same(high, p["B"] @ K)
        same(p["B"], [[1.8, 0, 51.2], [0, 1.8, 0], [0, 0, 1]])
        np.testing.assert_array_equal(c["indices"], INDEX)
        np.testing.assert_array_equal(g["indices"], INDEX)
        np.testing.assert_array_equal(c["valid"], COMMON)
        np.testing.assert_array_equal(np.load(rec / "valid.npy"), COMMON)
        same(c["K_common"], K)
        same(g["K_common"], K)
        same(g["T"], T)
        same(c["target_c2w_scene_units"], np.linalg.inv(T[1:]))
        M = c["common_to_616"]
        same(c["K_616"], M @ K)
        same(g["K"], c["K_616"])
        same(M, c["source_to_616"] @ p["B"])
    y, x = np.mgrid[:320, :512]
    uv = M @ np.stack((x + .5, y + .5, np.ones_like(x))).reshape(3, -1)
    u, v = (uv[:2] - .5).reshape(2, 320, 512).astype("f")
    np.testing.assert_array_equal((u >= 0) & (u <= 615) & (v >= 0) & (v <= 335), COMMON)
    other = BASE / name / "gen3c" if full else None
    if other:
        meta = read(other / "config.json")
        assert meta["status"] == "complete" and meta["scene"] == key
        assert meta["pose_sha"] == cfg["pose_sha"] and meta["source_sha"] == cfg["source_sha"]
        assert meta["final_sha"] == sha(other / "final.png")
        assert np.load(other / "valid.npy")[COMMON].all()
        with np.load(other / "cameras.npz") as a:
            ids = INDEX * 5
            np.testing.assert_array_equal(a["frame_ids"][ids], ids)
            same(a["T_scene"][ids], T)
            # GEN3C uses integer pixel centres and scales translations to MoGe units.
            same(a["K_integer"][ids], np.array([[1.25, 0, -.5], [0, 1.25, -8.5], [0, 0, 1]]) @ high)
            scaled = T.copy()
            scaled[:, :3, 3] *= float(a["scale"])
            same(a["T_moge"][ids], scaled)
        frames = np.load(other / "frames.npy", mmap_mode="r")
        assert frames.shape == (121, 704, 1280, 3) and frames.dtype == np.uint8
    for i, j in enumerate(INDEX[1:], 1):
        for path in (hq / "A" / f"{j:02d}.png", hq / "video" / f"{j:02d}.png", rec / f"{i:02d}.png"):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
    angles = np.degrees(np.arccos(np.clip((T[:, :3, :3].trace(axis1=1, axis2=2) - 1) / 2, -1, 1)))
    assert abs(angles[-1] - row["angle"]) < .01
    if extra:
        title, desc, left, top = row["title"], row["focus"], row["x"], row["y"]
    else:
        title, desc, left, top = FOCUS[name]
    item = dict(name=name, group="新增组" if extra else "原组", title=title, desc=desc,
                angles=angles.round(2).tolist(), box=[left, top - TOP])
    return item, hq, rec, other, u, v


def rgb(path, size):
    with Image.open(path) as im:
        assert im.size == size, (path, im.size)
        return im.convert("RGB")


def center(path):
    return rgb(path, (1024, 576)).resize((512, 320), Image.Resampling.LANCZOS, box=(51.2, 0, 972.8, 576))


def preview(im):
    assert im.size == (512, 320)
    im = im.crop((0, TOP, 512, BOTTOM))
    buffer = io.BytesIO()
    if WEBP:
        im.save(buffer, format="WEBP", quality=92, method=3)
    else:
        im.save(buffer, format="JPEG", quality=95, subsampling=0)
    mime = "webp" if WEBP else "jpeg"
    return f"data:image/{mime};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def pack(item, hq, rec, other, u, v):
    # Slot zero is never an autoencoder reconstruction or Gaussian rendering.
    item["frames"] = [[preview(center(hq / "source.png"))]]
    archive = np.load(other / "frames.npy", mmap_mode="r") if other else None
    for i, j in enumerate(INDEX[1:], 1):
        flash = center(hq / "A" / f"{j:02d}.png")
        raw = center(hq / "video" / f"{j:02d}.png")
        generated = np.asarray(rgb(rec / f"{i:02d}.png", (616, 336)))
        mapped = cv.remap(generated, u, v, cv.INTER_LANCZOS4, borderMode=cv.BORDER_REPLICATE)
        # The archived final was remapped from float before quantization.
        if i == 7:
            genrec = rgb(rec / "final.png", (512, 320))
            np.testing.assert_allclose(mapped[COMMON], np.asarray(genrec)[COMMON], atol=3, rtol=0)
            for im, file in [(flash, "render.png"), (raw, "raw.png")]:
                path = hq / "post" / file
                if path.is_file():
                    np.testing.assert_array_equal(np.asarray(im), np.asarray(rgb(path, (512, 320))))
        else:
            genrec = Image.fromarray(mapped)
        images = [flash, raw, genrec]
        if archive is not None:
            padded = Image.new("RGB", (1280, 720))
            padded.paste(Image.fromarray(archive[j * 5]), (0, 8))
            gen3c = padded.resize((512, 320), Image.Resampling.LANCZOS, box=(64, 0, 1216, 720))
            if i == 7:
                saved = np.asarray(rgb(other / "final.png", (512, 320)))
                np.testing.assert_array_equal(np.asarray(gen3c)[COMMON], saved[COMMON])
            images.append(gen3c)
        item["frames"].append([preview(im) for im in images])
    return item


def build(full, check):
    methods = ["flash", "view", "genrec"] + (["gen3c"] if full else [])
    jobs = []
    keys, names = set(), set()
    for extra, root in ((False, RESULTS / "detail20"), (True, BASE / "extra")):
        rows = read(root / "choices.json")
        assert len(rows) == 6
        for r in rows:
            assert r["scene"] not in keys and r["n"] not in names
            keys.add(r["scene"])
            names.add(r["n"])
            jobs.append(prepare(r, extra, full))
            print("verified", r["n"], r["scene"], flush=True)
    if check:
        return
    out = BASE / "sequence" / ("_".join(methods) + ".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix, suffix = HTML.split("__PAYLOAD__")
    partial = out.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8") as f:
        f.write(prefix + '{"labels":' + json.dumps([TITLES[m] for m in methods]) + ',"items":[')
        for i, job in enumerate(jobs):
            if i:
                f.write(",")
            item = pack(*job)
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"))
            del item["frames"]
            print("packed", item["name"], flush=True)
        f.write("]}" + suffix)
    partial.replace(out)
    print(out, out.stat().st_size, "bytes")


HTML = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>20° 新视角 · 十二景同步查看</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1740px;padding:24px;background:#f2f5f7;color:#163950;
font:15px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(24px,3vw,33px);margin:0}p{color:#526c7c;margin:5px 0}small{letter-spacing:.1em;color:#086457;font-weight:700}
nav,header,.tools{display:flex;align-items:center;gap:8px;flex-wrap:wrap}header{justify-content:space-between}
nav{margin:10px 0}button,select{font:inherit;color:inherit;cursor:pointer;padding:6px 10px;background:white;border:1px solid #cbd7df;border-radius:7px}
button[aria-pressed=true],#play{background:#163950;color:white;border-color:#163950}
section{background:white;border-radius:12px;border:1px solid #dee7eb;padding:15px;margin-top:16px}
input{accent-color:#087260}input[type=range]{width:100%;cursor:pointer;margin:14px 0}
#grid{display:grid;grid-template-columns:repeat(var(--cols),minmax(0,1fr));gap:10px;margin:12px auto}
#grid.big{grid-template-columns:repeat(2,minmax(0,1fr))}#grid.src{grid-template-columns:1fr;max-width:850px}
figure{margin:0;min-width:0}figcaption{text-align:center;font-weight:650;padding:5px;background:#e9f0f5}
canvas{display:block;width:100%;cursor:crosshair}canvas+canvas{margin-top:7px;cursor:default}canvas[hidden]{display:none}
#status{font-size:17px}#note{font-size:13px}#frame{font-weight:bold;color:#08695a}
@media(max-width:1100px){#grid{grid-template-columns:repeat(2,minmax(0,1fr))}body{padding:13px}}
@media(max-width:650px){nav button{font-size:13px}body,section{padding:9px}#grid.big{grid-template-columns:1fr}}
</style></head><body>
<small>第四章　 /　开发样本 · 12 景</small><h1>转过 20°，结构能保持吗？</h1>
<p>沿同一相机轨迹查看 8 个机位。机位 0 单独展示真实输入图，机位 1–7 同步展示各方法结果。页面不含目标实拍（GT），只供目视核验。</p>
<nav id="first"><b>原组</b></nav><nav id="extra"><b>新增</b></nav>
<section><header><b id="status"></b><div class="tools">
<button id="prev" aria-label="上个机位">←</button><button id="play">播放</button>
<button id="next" aria-label="下个机位">→</button>
<select id="rate" aria-label="播放速度"><option value="1500">慢速</option><option value="850" selected>常速</option><option value="400">快速</option></select>
<span id="frame"></span></div></header>
<input type="range" min="0" max="7" step="1" value="0" id="slider" aria-label="选择机位">
<header><div class="tools"><label><input id="zoom" type="checkbox" checked>同步放大</label>
<label><input id="big" type="checkbox">加大画面</label><button id="reset">恢复红框</button></div><span id="note"></span></header>
<div id="grid"></div>
<p id="help"></p><p>点击任意画面可移动全部红框。红框固定在图像坐标上，沿途不会跟踪物体。键盘 ← → 切换机位，空格播放或暂停。</p></section>
<p>所有画面取 512 × 310 共同视野。ViewCrafter 展示未经校色的生成帧。相机按请求位姿对齐，各模型画面仍可能偏离轨迹。压缩预览不参与评分。</p>
<script>
const data=__PAYLOAD__,el=id=>document.getElementById(id),grid=el('grid'),ids=[0,3,7,10,14,17,21,24];
let scene=0,pos=0,timer=null,box,version=0,cache=new Map(),current=[];
function pause(){clearInterval(timer);timer=null;el('play').textContent='播放'}
function start(){pause();timer=setInterval(()=>show((pos+1)%8),Number(el('rate').value));el('play').textContent='暂停'}
function toggle(){if(timer)pause();else{show((pos+1)%8);start()}}
function sync(){
 const [x,y]=box,zoom=el('zoom').checked;
 for(const [img,main,crop] of current){
  const ctx=main.getContext('2d');ctx.drawImage(img,0,0);crop.hidden=!zoom;
  if(zoom){ctx.strokeStyle='#ff283b';ctx.lineWidth=2;ctx.strokeRect(x+1,y+1,198,122);
   crop.getContext('2d').drawImage(img,x,y,200,124,0,0,500,310)}
 }
}
function load(src){const img=new Image();img.src=src;return img.decode().then(()=>img)}
async function show(j){
 const id=++version,s=data.items[scene];pos=j;el('slider').value=j;
 if(!cache.has(j))cache.set(j,Promise.all(s.frames[j].map(load)));
 let pics;
 try{pics=await cache.get(j)}catch(e){if(version===id){pause();el('status').textContent='图片解码失败，请换用新版浏览器'}return}
 if(id!==version)return;
 el('status').textContent=s.name+'　'+s.title+'　/　'+s.group;
 el('frame').textContent='机位 '+j+' / 7　'+s.angles[j].toFixed(2)+'°';
 el('note').textContent=j===0?'唯一真实输入图':'Flash3D、ViewCrafter 第 '+ids[j]+' 帧　·　GenRec 第 '+j+' 帧'+(pics.length===4?'　·　GEN3C 第 '+ids[j]*5+' 帧':'');
 el('help').textContent='末帧关注位置　'+s.desc;
 grid.classList.toggle('src',j===0);grid.style.setProperty('--cols',pics.length);
 grid.replaceChildren();current=[];
 pics.forEach((pic,i)=>{
  let fig=document.createElement('figure'),cap=document.createElement('figcaption');
  let main=document.createElement('canvas'),crop=document.createElement('canvas');
  cap.textContent=j?data.labels[i]:'真实首帧 · 机位 0';
  main.width=512;main.height=310;crop.width=500;crop.height=310;
  main.onclick=e=>{let r=main.getBoundingClientRect();
   box=[Math.max(0,Math.min(312,Math.round((e.clientX-r.left)/r.width*512)-100)),
        Math.max(0,Math.min(186,Math.round((e.clientY-r.top)/r.height*310)-62))];el('zoom').checked=true;sync()};
  fig.append(cap,main,crop);grid.append(fig);current.push([pic,main,crop]);
 });sync();
}
function choose(n){
 pause();scene=n;cache.clear();box=data.items[n].box;
 for(const b of document.querySelectorAll('nav button'))b.setAttribute('aria-pressed',Number(b.dataset.scene)===n);
 show(pos);
}
data.items.forEach((s,i)=>{const b=document.createElement('button');b.dataset.scene=i;b.textContent=s.name+' '+s.title;
 b.onclick=()=>choose(i);el(i<6?'first':'extra').append(b)});
function step(offset){pause();show((pos+offset+8)%8)}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);el('play').onclick=toggle;
el('rate').onchange=()=>{if(timer)start()};el('slider').oninput=e=>{pause();show(Number(e.target.value))};
el('zoom').onchange=sync;el('big').onchange=e=>grid.classList.toggle('big',e.target.checked);
el('reset').onclick=()=>{box=data.items[scene].box;el('zoom').checked=true;sync()};
document.onkeydown=e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==='SELECT')return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
 if(e.code==='Space'&&e.target.type!=='checkbox'){e.preventDefault();if(!e.repeat)toggle()}
};
document.onvisibilitychange=()=>{if(document.hidden)pause()};choose(0);
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen3c", action="store_true", help="Also show the archived GEN3C sequence")
    parser.add_argument("--check", action="store_true", help="Only verify the calibrations and file availability")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions for camera checks")
    build(args.gen3c, args.check)
