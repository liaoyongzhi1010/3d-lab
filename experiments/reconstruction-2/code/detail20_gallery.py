"""Build annotated sheets from the final locked image buffers and export the audit trail."""
from detail20_plates import names,rows,base,font
from detail20_ref import digest,methods
from region500_metrics import dump
import json
from PIL import Image, ImageDraw
from pathlib import Path

def make():
    tags=['Flash3D','视频末帧 · 邻近机位','等权 120 步','局部补点再优化','同机位实拍']
    files=['W.png','sweep/video/24.png','Uniform.png','Joint.png','GT.png']
    assert len(rows())==6
    colors=['#cf2424','#cf2424','#cf2424','#009454','#cf2424']
    provenance=[]
    for zoom in [False,True]:
        w=304
        h=228 if zoom else 190
        top=89
        pitch=h+40
        out=Image.new('RGB',(5*(w+6)+18,top+pitch*6+30),'#ffffff')
        p=ImageDraw.Draw(out)
        def text(x,y,t,size=20,c='#203b55',anchor='lt'):
            p.text((x,y),t,fill=c,font=font(size),anchor=anchor)
        text(12,10,('固定区域放大' if zoom else '约 20° 新视角')+'     /     视频中的轮廓能否保留到三维场景？',27)
        for j,label in enumerate(tags):
            text(12+(w+6)*j+w/2,55,label,22,anchor='mt')
        for i,r in enumerate(rows()):
            k=r['scene']
            old=base/k
            x,y=r['x'],r['y']
            v=top+i*pitch
            t=json.loads((old/'second/verify.json').read_text())
            if not zoom:
                provenance.append(dict(n=r['n'],scene=k,video_sha=digest(old/'sweep/video/24.png'),camera_sha=digest(old/'sweep/poses.npz'),
                    inputs=json.loads((old/'sweep/video/complete.json').read_text())['sha256_inputs'],lock=digest(base/'lock.json'),gt_sha=digest(old/'GT.png'),gt_aux_sha=digest(old/'second/GT.png')))
            text(13,v+4,f"{r['n']:03d}    {names[r['n']]}     {r['angle']:.2f}°      未覆盖内部 {r['area']:.1%}",18)
            for j,f in enumerate(files):
                if j in [0,2,3]:assert digest(old/f)==t['hashes'][f[:-4]][0]
                img=Image.open(old/f).convert('RGB')
                assert img.size==(512,320)
                if zoom:img=img.crop((x,y,x+160,y+120))
                l,u=12+j*(w+6),v+31
                out.paste(img.resize((w,h),Image.Resampling.LANCZOS),(l,u))
                if not zoom:
                    p.rectangle((l+round(x*w/512),u+round(y*h/320),l+round((x+159)*w/512),u+round((y+119)*h/320)),outline=colors[j],width=2)
        text(12,out.height-25,'视频列与实拍相差半个合成步长。其余列均按实拍相机渲染。绿框只标识实验方法。',17)
        out.save(base/('crops.jpg' if zoom else 'overview.jpg'),quality=96,subsampling=0)
    dump(base/'provenance.csv',provenance)
if __name__=='__main__':make()
