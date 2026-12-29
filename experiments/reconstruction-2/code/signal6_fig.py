"""Matched crops of untouched rendered pixels. Video thumbnails are labeled separately."""
from signal6_score import *
from focus4_pcd import keypose
from stretch3_fig import names
from PIL import ImageFont
def make(name,groups,captions):
    assert len(groups)==len(captions)
    out=dest/name
    out.mkdir(exist_ok=True)
    for j in (24,25):
        w=292*len(groups)
        panel=Image.new('RGB',(w,1054),'white')
        label(panel,w/2,26,'约 '+('20°' if j==24 else '18°')+' 实拍机位  ·  同坐标局部对照',25)
        for a,title in enumerate(captions):label(panel,146+292*a,68,title,19)
        for i,r in enumerate(cases()):
            d,src,old,K,T,other=setup(r)
            n=r['n']
            x,y=regions[n]
            rect=x,y,x+160,y+110
            top=96+319*i
            for a,g in enumerate(groups):
                p=reference(r,j) if g=='GT' else (d if g in ['W','F4Complete'] else dest/d.name)/f'{g}_{j}.png'
                im=Image.open(p).convert('RGB')
                small=im.resize((280,175),Image.Resampling.LANCZOS)
                ImageDraw.Draw(small).rectangle(tuple(round(k*280/512) for k in rect),outline='#fc2426',width=2)
                left=a*292+6
                panel.paste(small,(left,top))
                detail=im.crop(rect).resize((192,132),Image.Resampling.BICUBIC)
                ImageDraw.Draw(detail).rectangle((0,0,191,131),outline='#fb292b',width=2)
                panel.paste(detail,(left+44,top+178))
                if a==0: label(panel,left+33,top+16,names[n],15,'#fff')
        panel.save(out/f'{j}.jpg',quality=96,subsampling=0)
def maps():
    im=Image.new('RGB',(1560,688),'white')
    for a,title in enumerate(['真实首帧','512 生成末帧','分区','联合权重','实拍（仅参考）']):label(im,a*312+156,30,title,20)
    for i,r in enumerate(cases()):
        d,src,*_=setup(r)
        s=keypose(d)[0]
        m=np.load(dest/d.name/'m24.npy')
        seg=np.where(m[1]>0,1,np.where(m[0]>0,0,2))
        shows=[Image.open(s/'source.png'),Image.open(s/'video'/'24.png'),
               Image.fromarray(np.uint8([[51,110,151],[229,157,68],[32,175,126]])[seg]),
               Image.fromarray(np.uint8(255*weight(m,'Both'))),Image.open(reference(r,24))]
        for a,u in enumerate(shows):im.paste(u.convert('RGB').resize((302,189),Image.Resampling.LANCZOS),(a*312+5,58+194*i))
    label(im,780,662,'蓝色为投影覆盖，橙色为边界，绿色为新显露内部。权重越白越高。生成末帧与实拍机位相差约 0.42°。',19)
    im.save(dest/'maps.jpg',quality=96,subsampling=0)
if __name__=='__main__':
    if sys.argv[1]=='first':
        maps()
        make('first',['W','Equal','Photo','Both','GT'],['Flash3D','等权','原图核对 + 边界降权','联合核对 + 边界降权','同机位实拍'])
    else:make(sys.argv[1],sys.argv[2].split(','),sys.argv[3].split(','))
