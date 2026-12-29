"""Frozen Zero123++ v1.1. Counterfactual VAE condition; no GT or image scores in generation."""
import os,sys,time,hashlib,json
from pathlib import Path
import torch,numpy as np
from PIL import Image,ImageFilter
from warm import preload
from suite import seed_all
BASE=Path('../inspect65')
GEO=Path('geometry')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(d,m):
    f=d/'meta.tmp';f.write_text(json.dumps(m,indent=1,allow_nan=False));f.replace(d/'meta.json')
def weak_image(im,i,arm):
    # Low-pass foreground appearance with premultiplied alpha, then restore original alpha.
    rgba=im.convert('RGBA')
    blur=rgba.convert('RGBa').filter(ImageFilter.GaussianBlur(im.width*.055)).convert('RGBA')
    blur.putalpha(rgba.getchannel('A'))
    if arm in ('E','D'):
        assert i=='H05'
        # Historical eye and equal-area control in 320x320 normalized reference coordinates.
        x,y,w,h=read('regions.json')[i]['ref']
        if arm=='D':x-=w
        a,b,u,v=[round(k*im.width/320) for k in (x,y,x+w,y+h)]
        k=rgba.copy();k.paste(blur.crop((a,b,u,v)),(a,b))
        blur=k
    comp=Image.new('RGB',rgba.size,(127,127,127));comp.paste(blur,mask=rgba.getchannel('A'))
    return comp
def occ(i,b):
    fp=GEO/(i+'-40.npz');g=np.load(fp)
    h=read(GEO/(i+'.json'))
    assert h['depth']==sha(b/'raw.png') and h['reference']==sha(b/'reference.png')
    q=((g['state'][:,6]==-1)&g['fg']).reshape(6,40,40)
    return q.reshape(3,2,40,40).transpose(0,2,1,3).reshape(120,80).copy(),sha(fp)
def digest_rng():
    return hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
class Blend:
    def __init__(self,p):
        self.pipe=p
        self.base_encode=p.encode_condition_image;p.encode_condition_image=self.encode
        self.base_forward=p.unet.unet.forward;p.unet.unet.forward=self.forward
    def start(self,i,b,arm,im,d):
        self.step=0;self.enc=0;self.tr=[];self.arm=arm;self.path=d
        self.wimg=weak_image(im,i,arm)
        self.wimg.save(d/'condition.png')
        m,self.geohash=occ(i,b)
        self.mask=torch.from_numpy(m).cuda()[None,None]
        self.pixel=int(m.sum())
    def encode(self,t):
        self.enc+=1
        if self.enc!=1 or self.arm=='F':return self.base_encode(t)
        weak=self.pipe.feature_extractor_vae(images=self.wimg,return_tensors='pt').pixel_values.to(t)
        assert weak.shape==t.shape
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.weak=self.base_encode(weak)
        full=self.base_encode(t)
        assert full.shape==self.weak.shape
        return full
    def forward(self,*args,**kw):
        step=self.step;self.step+=1
        if self.arm=='F':return self.base_forward(*args,**kw)
        original=kw['cross_attention_kwargs']
        cond=original['cond_lat']
        assert cond.shape[0]==2 and self.weak.shape[0]==1
        wkw=dict(kw,cross_attention_kwargs=dict(original,cond_lat=torch.cat([cond[:1],self.weak])))
        if self.arm in ('E','D','B'):return self.base_forward(*args,**wkw)
        assert self.arm=='O'
        # Same noisy six-view latent, CLIP, timestep, ControlNet residuals and RNG for both paths.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            weak=self.base_forward(*args,**wkw)[0]
        result=self.base_forward(*args,**kw)
        full=result[0]
        assert tuple(full.shape)==(2,4,120,80)
        delta=(weak[1:]-full[1:]).float()
        self.tr.append(torch.stack([delta.square().mean().sqrt(),(weak[0]-full[0]).abs().max()]))
        full[1:]=torch.where(self.mask,weak[1:],full[1:])
        return result
def run(p,m,tag):
    i,n,arm=tag.split('-');n=int(n)
    b=BASE/'bases'/i;f=BASE/'runs'/f'{i}-{n}';info=read(f/'F.json')
    assert info['steps']==36 and info['seed']==n and info['arm']=='F' and info['rgb']==sha(f/'F.png')
    assert info['depth']==sha(b/'raw.png') and info['reference']==sha(b/'reference.png')
    d=Path('runs')/tag;d.mkdir(parents=True,exist_ok=True)
    im=Image.open(b/'reference.png');m.start(i,b,arm,im,d)
    p.unet.conditioning_scale=.75
    seed_all(n);t=time.monotonic();s0=digest_rng()
    with torch.inference_mode():
        out=p(im,depth_image=Image.open(b/'raw.png').convert('RGBA'),num_inference_steps=36,guidance_scale=4.).images[0]
    s1=digest_rng()
    assert out.size==(640,960) and m.enc==2 and m.step==36
    out.save(d/'rgb.png')
    tr=torch.stack(m.tr).cpu().numpy() if m.tr else np.zeros((0,2))
    if len(tr):assert tr.shape==(36,2) and np.isfinite(tr).all() and tr[:,1].max()<.001
    dif=abs(np.asarray(out).astype(float)-np.asarray(Image.open(f/'F.png')))
    if arm=='F':assert dif.mean()<.1
    meta=dict(id=i,seed=n,arm=arm,rgb=sha(d/'rgb.png'),reference=info['reference'],depth=info['depth'],weights=info.get('weights'),
        strength=.75,steps=36,cfg=4,condition=sha(d/'condition.png'),geometry=m.geohash,source_rgb=info['rgb'],
        mask_cells=m.pixel,trace=tr.tolist(),cuda_before=s0,cuda_after=s1,max_diff_F=float(dif.max()),mae_F=float(dif.mean()),
        script=sha(__file__),seconds=round(time.monotonic()-t,2),device=torch.cuda.get_device_name(),peak_mib=torch.cuda.max_memory_reserved()/1048576)
    save(d,meta);print('GENERATED',tag,meta['seconds'],'mae',round(dif.mean(),4),'rng',s1[:9],flush=True)
if __name__=='__main__':
    todo=[k for k in sys.argv[1:] if not (Path('runs')/k/'meta.json').exists()]
    if todo:
        p=preload(True);m=Blend(p)
        for k in todo:run(p,m,k)
