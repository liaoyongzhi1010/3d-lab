"""Pre-existing regions only. These sheets are for visual review after sampling."""
from stats74 import HERE,PROJECT,PILOT,plan,read
from compare74 import matched, NAVY, GRAY, TEAL, PURPLE, label, METHODS, dashed
from PIL import Image,ImageDraw

def focus(i):
    rois=read(PROJECT/'inspect70/boxes.json')[i]
    js=[1,4] if i=='H05' else list(map(int,rois))
    assert len(js)==2
    table=[matched(plan[i],n) for n in plan[i]['seeds']]
    if not all(table):return
    cols=['A','F','G','U','GT']
    tilew,tileh,left,top=350,212,175,152
    size=(left+tilew*5+30,top+6*tileh+75)
    sheet=Image.new('RGB',size,'white')
    draw=ImageDraw.Draw(sheet)
    label(draw,32,42,f"{plan[i]['label']}   /   {i}     三个随机种子的局部结构",36,NAVY,True)
    label(draw,size[0]-30,43,'每个视角沿用相同的红框区域',25,GRAY,False,'rm')
    for m,a in enumerate(cols):
        name,_,color=METHODS[a]
        label(draw,left+tilew*(m+.5),111,a+'  '+name,27,color,True,'mm')
    for k,(_,grids) in enumerate(table):
        y=top+2*k*tileh
        draw.line((24,y-5,size[0]-24,y-5),'#BDD1E0',3)
        label(draw,24,y+tileh,'种子 '+str(plan[i]['seeds'][k]),24,GRAY)
        for row,v in enumerate(js):
            ypos=y+row*tileh
            label(draw,95,ypos+tileh*.5,f'V{v}',28,NAVY,True,'mm')
            x0,y0,w,h=rois[str(v)]
            # Pad each region identically across all arms. Do not stretch the aspect ratio.
            bw=tilew-10
            bh=tileh-10
            scale=min((bw-24)/w,(bh-24)/h)
            for m,a in enumerate(cols):
                tile=grids[a][v-1]
                factor=scale
                ox=x0+w/2-bw/(2*factor)
                oy=y0+h/2-bh/(2*factor)
                img=tile.transform((bw,bh),Image.Transform.AFFINE,
                       (1/factor,0,ox,0,1/factor,oy),resample=Image.Resampling.BICUBIC,fillcolor='#E9EFF3')
                x=left+m*tilew
                sheet.paste(img,(x,ypos))
                dashed(draw,x+round((x0-ox)*factor),ypos+round((y0-oy)*factor),round(w*factor),round(h*factor))
    label(draw,30,size[1]-35,'每两行对应同一次六视图生成。GT 仅作评价，同一视角的真值跨种子相同。',25,GRAY)
    path=HERE/'parts'/f'{i}.jpg'
    path.parent.mkdir(exist_ok=True)
    sheet.save(path,quality=96,subsampling=0)
    print(path)

if __name__=='__main__':
    for i in PILOT:focus(i)
