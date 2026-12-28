"""Draw identically placed rectangles. No filtering other than resampling."""
from stretch3_score import *
from PIL import ImageDraw,ImageFont
def label(im,x,y,text,size=21,color='#163550'):
    ImageDraw.Draw(im).text((x,y),text,font=ImageFont.truetype('cache/priqa/sc.ttf',size),fill=color,anchor='mm')
names={13:'吧台凳子',30:'旋转楼梯',38:'红木厨房'}
def show(name,g,idx=None):
    out=base/name
    out.mkdir(exist_ok=True)
    def save(im,s):
        im.save(out/(s+'.jpg'),quality=96,subsampling=0)
    for j in [24,25]:
        title='视频末帧机位' if j==24 else '留出机位'
        groups=['W','Video' if j==24 else 'Uniform',g,'GT']
        hdr=['Flash3D','ViewCrafter' if j==24 else '视频等权','优化后 3DGS','同机位实拍']
        sheet=Image.new('RGB',(1336,842),'white')
        for a,v in enumerate(hdr):label(sheet,174+332*a,21,v,24)
        for b,r in enumerate(cases()):
            n=r['n']
            if idx and n!=idx:continue
            other=setup(r)[5]
            deg=r['angle'] if j==24 else other['angle']
            x,y=regions[n]
            rect=x,y,x+160,y+110
            im=Image.new('RGB',(2088,752),'white')
            tag=f"{n:03}   {names[n]}     /     {deg:.2f}°  {title}     /     {g}"
            label(im,1044,24,tag,25)
            label(sheet,668,61+266*b,tag,19)
            for a,file in enumerate(pics(r,j,groups).values()):
                f=Image.open(file).convert('RGB')
                crop=f.crop(rect)
                pos=12+520*a
                label(im,pos+256,64,hdr[a],25)
                ImageDraw.Draw(f).rectangle((x,y,x+159,y+109),outline='#fe151c',width=2)
                im.paste(f,(pos,88))
                im.paste(crop.resize((464,319),Image.Resampling.BICUBIC),(pos+24,420))
                tile=crop.resize((320,220),Image.Resampling.BICUBIC)
                ImageDraw.Draw(tile).rectangle((0,0,319,219),outline='#fe151c',width=2)
                sheet.paste(tile,(14+332*a,81+266*b))
            save(im,f'{n:03}_{j}')
        if not idx:save(sheet,'detail'+str(j))
    if idx:return
    im=Image.new('RGB',(1572,1052),'white')
    for i,s in enumerate(['Flash3D','蓝   可靠可见     橙   拉伸风险及边界     紫   新显露','优化后 3DGS']):label(im,266+i*522,24,s,20)
    for b,r in enumerate(cases()):
        d=base/r['scene']
        x,y=regions[r['n']]
        for a,k in enumerate(['W','region',g]):
            f=Image.open(d/(k+'_24.png')).convert('RGB')
            ImageDraw.Draw(f).rectangle((x,y,x+159,y+109),outline='#fe151c',width=2)
            im.paste(f,(10+522*a,52+332*b))
    save(im,'zones')
if __name__=='__main__':show(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)

