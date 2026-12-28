"""Inspect the actual projection conditions and corresponding cached RGBs. No target reads."""
from detail20_plates import base,rows,names,font
from PIL import Image,ImageDraw
import json
def make():
    sheets=[]
    for r in rows():
        root=base/r['scene']/'sweep'
        if not (root/'video/complete.json').is_file():continue
        w,h=384,240
        img=Image.new('RGB',(1580,586),'white')
        pen=ImageDraw.Draw(img)
        def label(x,y,s,size):
            pen.text((x,y),s,font=font(size),anchor='lt',fill='#193750')
        label(12,7,f"{r['n']:03d}    {names[r['n']]}    /    上排为点云投影，下排为生成帧",24)
        for j,i in enumerate([12,18,21,24]):
            left=12+390*j
            label(left,48,f"第 {i} 帧     {i*r['angle']/23.5:.1f}°",21)
            for v,source in enumerate(['A','video']):
                im=Image.open(root/source/f'{i:02}.png').convert('RGB')
                assert im.size==(512,320)
                img.paste(im.resize((w,h),Image.Resampling.LANCZOS),(left,80+v*246))
        sheets.append(img)
        img.save(base/'plates'/f"{r['n']:03d}_process.jpg",quality=95,subsampling=0)
    if len(sheets)==6:
        for start in [0,3]:
            grid=Image.new('RGB',(1580,586*3),'white')
            for i,im in enumerate(sheets[start:start+3]):grid.paste(im,(0,i*586))
            grid.resize((1185,1319),Image.Resampling.LANCZOS).save(base/f"process{start//3+1}.jpg",quality=94,subsampling=0)
if __name__=='__main__':make()
