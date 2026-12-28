"""Make matched comparison plates with pre-registered coordinates. No relighting or retouching."""
from detail20_run import rows,base,paths
from PIL import Image,ImageDraw,ImageFont
import sys,json
from pathlib import Path
from hashlib import sha256
from region500_metrics import dump
names={102:'白色楼梯',123:'厨房与楼梯',38:'红木厨房与层架',30:'木质旋梯',78:'储物间与门框',13:'厨房与侧窗'}
dest=base/'plates'
dest.mkdir(exist_ok=True)
def font(n):return ImageFont.truetype('cache/priqa/sc.ttf',n)
def panel(r,method='Uniform',preview=False):
    k=r['scene'];folder=base/k
    x,y=r['x'],r['y']
    files={'Input':base/'init'/k/'wide.png','Flash3D':folder/'W.png','Video':folder/'sweep/video/24.png','Equal':folder/'Uniform.png'}
    if not preview:
        files.update(Result=folder/(method+'.png'),GT=folder/'GT.png')
    shots={name:Image.open(fn).convert('RGB') for name,fn in files.items()}
    labels={'Input':'单张输入','Flash3D':'Flash3D','Video':'生成视频 · 近邻机位','Equal':'视频等权','Result':method,'GT':'同机位实拍'}
    top=['Input','Flash3D','Video','Equal'] if preview else ['Input','Flash3D','Result','GT']
    lower=['Flash3D','Video','Equal'] if preview else ['Video','Equal','Result','GT']
    ww=2120
    img=Image.new('RGB',(ww,890),'white')
    draw=ImageDraw.Draw(img)
    def put(x,y,s,n=26,anchor='mt',color='#153451'):
        draw.text((x,y),s,font=font(n),fill=color,anchor=anchor)
    put(12,9,f"{r['n']:03d}   {names[r['n']]}     {r['angle']:.2f}°     首帧未覆盖 {r['area']:.1%}",28,'lt')
    put(ww-16,10,'预览 · 未读取实拍' if preview else '单图重建    /    真实留出帧 '+str(r['target']),25,'rt','#476779')
    for j,g in enumerate(top):
        left=12+j*528
        source=g=='Input'
        yy=71 if source else 55
        im=shots[g].resize((512,288),Image.Resampling.LANCZOS) if source else shots[g]
        assert im.width==512 and (source or im.height==320)
        img.paste(im,(left,yy))
        draw.rectangle((left,yy,left+511,yy+im.height-1),outline='#303840',width=2)
        if not source and g!='GT':
            draw.rectangle((left+x,yy+y,left+x+159,yy+y+119),outline=('#db2721' if g=='Flash3D' else '#1bca50' if g=='Result' else '#e25c23'),width=5)
        put(left+256,390,labels[g],30)
    for j,g in enumerate(lower):
        l=int(ww/len(lower)*(j+.5))
        put(l,466,labels[g],26)
        img.paste(shots[g].crop((x,y,x+160,y+120)).resize((480,360),Image.Resampling.LANCZOS),(l-240,510))
    file=dest/(f"{r['n']:03d}_"+('preview' if preview else method))
    for suffix,pic,w in [('',img,2120),('_small',img,1350),('_line',img.crop((0,0,ww,442)),1350)]:
        pic.resize((w,round(pic.height*w/ww)),Image.Resampling.LANCZOS).save(str(file)+suffix+'.jpg',quality=95,subsampling=0)
    return dict(scene=k,n=r['n'],variant=method,x=x,y=y,**{tag:sha256(p.read_bytes()).hexdigest() for tag,p in files.items()})
def preview():
    for r in rows():
        if (base/r['scene']/'Uniform.json').exists():panel(r,preview=True)
def final():
    q=json.loads((base/'lock.json').read_text())
    data=[]
    for r in rows():
        for method in q['gallery']:data.append(panel(r,method))
    dump(base/'plates.csv',data)
if __name__=='__main__':{'preview':preview,'final':final}[sys.argv[1]]()

