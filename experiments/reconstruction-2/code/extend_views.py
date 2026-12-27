"""Per-scene inspection of all reserved cameras with no fitted parameters."""
from extend_report import paths, OUT, folder, box, regions, image, canvas, RED, TEAL, LABELS, load
from PIL import Image
import numpy as np

def sheet(n, name):
    k,b,d,a,gen,held = paths(n)
    assert len(held)==3 and set(held).isdisjoint(gen)
    rows = {r['group']:r for r in load(OUT/'held_scenes.csv')
            if r['scene']==k and r['view']=='held' and r['region']=='new'}
    page,draw,text = canvas(1380,1052)
    text(22,16,LABELS[n]+'    三个真实留出机位',30,TEAL)
    text(22,66,'每行的红框由同一张几何掩码确定。下方指标为该场景三个机位的新显露区均值。',21)
    for col,(g,title) in enumerate(zip(('A','B','Depth','GT'),('Flash3D','单视频等权','结构补全','同机位实拍'))):
        x = 128+col*313
        color = TEAL if col==2 else '#183450'
        text(x,110,title,25,color)
        for j,i in enumerate(held):
            y = 156+j*250
            if not col:
                ang = np.degrees(np.arccos(np.clip((a['T'][i,:3,:3].trace()-1)/2,-1,1)))
                text(20,y+75,f'第 {i} 帧',21)
                text(20,y+113,f'{ang:.1f}°',21,TEAL)
            u,v = box(regions(d,i)['new'])
            tile = image(folder(n,g)/f'{i:02}.png').crop((u,v,u+160,v+120))
            page.paste(tile.resize((296,222),Image.Resampling.LANCZOS),(x,y))
            draw.rectangle((x,y,x+295,y+221),outline=RED,width=2)
        for z,(key,label) in enumerate(zip(('psnr','ssim','lpips'),('PSNR ↑','SSIM ↑','LPIPS ↓'))):
            y = 914+z*42
            if not col:
                text(20,y,label,20)
            val = '实拍参照' if g=='GT' else format(float(rows[g][key]),'.4f')
            text(x,y,val,21,color)
    page.save(OUT/(name+'.jpg'),quality=93,subsampling=0)

if __name__=='__main__':
    for n,name in enumerate(('rail','window','ceiling')):
        sheet(n,name)
