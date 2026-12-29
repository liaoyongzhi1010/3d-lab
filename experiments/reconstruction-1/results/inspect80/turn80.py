"""Offline three-way turntable from saved 3D Gaussian PLYs only. No GT is used.
Run python turn80.py N04-42 H05-42 with NumPy, Pillow and clang++ or g++.
"""
import argparse,base64,ctypes as C,io,json,os,subprocess,tempfile,time
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
BASE=Path(os.environ.get('CH3_BASELINE', ROOT.parent/'inspect77'))
def read(p): return json.loads(p.read_text())
def load(p,expected,transpose=False):
    assert sha256(p.read_bytes()).hexdigest()==expected,p
    with p.open('rb') as f:
        cols=[]
        assert f.readline().strip()==b'ply' and b'binary_little_endian' in f.readline()
        while True:
            row=f.readline().decode().strip().split()
            if row[0]=='end_header':break
            if row[0]=='element':n=int(row[2])
            if row[0]=='property':assert row[1]=='float';cols.append(row[2])
        table=np.fromfile(f,dtype='<f4').reshape(n,len(cols))
    def take(k,l):return table[:,[cols.index(k+str(j)) for j in range(l)]]
    points=np.empty((n,25),np.float32)
    points[:,:3]=table[:,:3]
    q=take('rot_',4);w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True).clip(1.e-12)).T
    # Columns of the 3D rotation, each scaled by its corresponding std.
    axis=np.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y),
                   2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x),
                   2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],1).reshape(n,3,3)
    axis*=np.exp(take('scale_',3))[:,:,None]
    points[:,3:12]=axis.reshape(n,9)
    points[:,12:15]=.5+.28209479177387814*take('f_dc_',3)
    points[:,15:24]=0.
    if 'f_rest_0' in cols:
        sh=take('f_rest_',9)
        points[:,15:24]=sh.reshape(n,3,3).transpose(0,2,1).reshape(n,9) if transpose else sh
    points[:,24]=1/(1+np.exp(-table[:,cols.index('opacity')].clip(-80,80)))
    assert np.isfinite(points).all()
    return points

def camera(az,el=0):
    a,h=np.deg2rad([az,el]); d=-np.array([np.cos(a)*np.cos(h),np.sin(a)*np.cos(h),np.sin(h)])
    x=np.cross([0,0,-1],d);x/=np.linalg.norm(x)
    v=np.eye(4);v[:3,:3]=[x,np.cross(d,x),d];v[2,3]=2.
    return v

def model(tag,m,lib,transpose=False):
    ref=BASE/'fields'/tag
    if m=='fs':
        meta=read(ref/'F-field.json')
        anchor=np.linalg.inv(np.load(ref/'F-poses.npz')['render'][0].astype(float))
        ratio=1/meta['scale']
        paths=[ROOT/'models'/m/tag/'F.ply',ref/'F.ply',ROOT.parent/'inspect79/models/fields'/tag/'F.ply']
        rgb=Image.open(ref/'F-field.png').crop((0,0,320,320))
    else:
        folder=ROOT/m/tag
        meta=read(folder/'record.json')
        paths=[ROOT/'models'/m/tag/'field.ply',folder/'field.ply']
        rgb=Image.open(folder/'N1.png')
        if m=='geo':
            ratio=meta['diagnostics']['world_scale']
            anchor=camera(90);anchor[2,3]*=ratio
        else:
            ratio=meta['diagnostics']['scale']
            anchor=np.array(meta['diagnostics']['target_w2c'][0])
    xyz=load(next(p for p in paths if p.is_file()),meta['ply'],transpose)
    def draw(az,el=0.):
        rel=camera(az,el)@np.linalg.inv(camera(90))
        rel[:3,3]*=ratio
        view=np.ascontiguousarray(rel@anchor,np.float32)
        f=160./np.tan(np.deg2rad(47.1)/2)
        image=np.empty((320,320,3),np.uint8)
        lib.render(C.c_void_p(xyz.ctypes.data),len(xyz),C.c_void_p(view.ctypes.data),
                   C.c_float(f),dict(fs=1,geo=2,splat=0)[m],C.c_void_p(image.ctypes.data))
        return image
    pred=draw(90)
    target=np.asarray(rgb,dtype=float)
    mask=np.max(abs(target-128),-1)>5
    err=abs(target-pred)
    stats=dict(ply=meta['ply'],mae=float(err.mean()),foreground_mae=float(err[mask].mean()),rmse=float(np.sqrt((err**2).mean())))
    print(tag,m,stats,flush=True)
    return draw,stats
def compile_cpu(tmp):
    so=str(Path(tmp)/'turn80.so')
    subprocess.run([os.getenv('CXX','c++'),'-std=c++17','-O3','-fPIC','-shared',str(ROOT/'turn80.cpp'),'-o',so],check=True)
    lib=C.CDLL(so);lib.render.restype=None;return lib

HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>3DGS 旋转对照 · TAG</title>
<style>
body{font:16px/1.6 -apple-system,system-ui,sans-serif;background:#f0f4f7;color:#123047;margin:0}
main{max-width:1340px;padding:3vw;margin:auto}h1{font-size:clamp(19px,3vw,34px)}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
figure{margin:0;background:white;border-radius:10px;overflow:hidden;text-align:center;font-size:clamp(11px,2vw,20px);font-weight:600}
figcaption{padding:10px 0}canvas{display:block;width:100%;height:auto}nav{display:flex;align-items:center;gap:12px;margin-top:20px}
button{font:inherit;background:#006961;color:white;border:0;border-radius:8px;padding:8px 20px;cursor:pointer}input{flex:1;min-width:40px;accent-color:#006961}
output{font-variant-numeric:tabular-nums;min-width:48px;text-align:right}p,small{color:#456075}
@media(max-width:600px){.grid{gap:3px}main{padding-top:12vh}}
</style><main><h1>TAG　·　三个重建器的同机位环视</h1>
<p>同一组六视图，沿相同轨迹查看重建结果。拖动滑块或使用左右键可逐帧检查。</p>
<div class="grid"><figure><figcaption>FreeSplatter-O</figcaption><canvas width="320" height="320"></canvas></figure>
<figure><figcaption>GeoLRM</figcaption><canvas width="320" height="320"></canvas></figure>
<figure><figcaption>SplatAnything</figcaption><canvas width="320" height="320"></canvas></figure></div>
<nav><button id="play">播放</button><input id="angle" aria-label="方位角" type="range" min="0" value="0"><output id="degrees"></output></nav>
<p>固定深度引导 0.75　·　仰角 ELEV°　·　CNT 个机位　·　每格 320 × 320 像素</p>
<small>逐帧从各自保存的三维高斯独立渲染，使用原实验的相机配准。CPU 预览与 A6000 原生渲染可能存在细微像素差异，评分采用原始实验图。</small></main>
<script>
const imgs=DATA.map(s=>{const im=new Image();im.src='data:image/png;base64,'+s;return im});
const ctx=[...document.querySelectorAll('canvas')].map(c=>c.getContext('2d'));
const btn=document.querySelector('#play'),slider=document.querySelector('#angle'),label=document.querySelector('#degrees');
slider.max=imgs.length-1;
let interval=null;
function paint(k){
  k=(k+imgs.length)%imgs.length;slider.value=k;
  label.textContent=Math.round((90+k*360/imgs.length)%360)+'°';
  const img=imgs[k];if(img.complete){ctx.forEach((c,i)=>c.drawImage(img,320*i,0,320,320,0,0,320,320))}
  else img.onload=()=>{if(+slider.value===k)paint(k)};
}
function stop(){clearInterval(interval);interval=null;btn.textContent='播放'}
btn.onclick=()=>{if(interval)stop();else{interval=setInterval(()=>paint(+slider.value+1),10000/imgs.length);btn.textContent='暂停'}};
slider.oninput=()=>{stop();paint(+slider.value)};
document.onkeydown=e=>{if(!['ArrowRight','ArrowLeft'].includes(e.key))return;e.preventDefault();stop();paint(+slider.value+(e.key==='ArrowRight'?1:-1))};
paint(0);
</script></html>"""

def go(tag,lib,args):
    models={}
    quality={}
    for m in ('fs','geo','splat'):
        # FreeSplatter writes SH1 in basis-major order. Geo and Splat use DC only.
        models[m],quality[m]=model(tag,m,lib,True)
        if quality[m]['foreground_mae']>.5 or quality[m]['rmse']>.5:
            raise ValueError(f'{tag} {m} N1 disagrees with stored reference')
    if args.check:return
    def frame(i):
        az=(90+360*i/args.steps)%360
        arr=np.concatenate([draw(az,args.elevation) for draw in models.values()],axis=1)
        f=io.BytesIO();Image.fromarray(arr).save(f,format='PNG',compress_level=3)
        return base64.b64encode(f.getvalue()).decode()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        data=list(pool.map(frame,range(args.steps)))
    html=HTML.replace('TAG',tag).replace('ELEV',str(args.elevation)).replace('CNT',str(args.steps)).replace('DATA',json.dumps(data))
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/(tag+'.html')
    path.write_text(html,encoding='utf8')
    path.with_suffix('.json').write_text(json.dumps(dict(tag=tag,steps=args.steps,elevation=args.elevation,reference='N1',rgb_range=255,quality=quality),indent=2))
    print('Saved',path,flush=True)

if __name__=='__main__':
    import re
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags',nargs='+')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--steps',type=int,default=72)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--elevation',type=float,default=10.)
    parser.add_argument('--out',type=Path,default=ROOT/'turn')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=compile_cpu(tmp)
        for tag in args.tags:
            assert re.fullmatch('[A-Z][0-9]+-[0-9]+',tag)
            go(tag,lib,args)
