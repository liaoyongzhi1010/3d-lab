"""Render evidence of additions. Never use the photo to select the side or the fit."""
from focus4_side import *
from focus4_pcd import keypose
def panel(g):
    out=base/g
    out.mkdir(exist_ok=True)
    for j in [24,25]:
        overview=Image.new('RGB',(1616,814),'white')
        strips=Image.new('RGB',(1114,1056),'white')
        hdr=['输入图像','Flash3D','补充后 3DGS','实拍 GT']
        captions=['Flash3D','点云引导视频¹' if j==24 else '同视频等权','移除新增高斯','补充后 3DGS','实拍 GT']
        for a,v in enumerate(hdr):label(overview,202+a*404,19,v,23)
        for a,v in enumerate(captions):label(strips,194+a*204,22,v,19)
        for i,r in enumerate(cases()):
            d,src,old,K,T,other=setup(r)
            s,pose,key,_=keypose(d)
            box=edgebox(r)
            x,y,x1,y1=box
            photos=[d/f'W_{j}.png',s/'video/24.png' if j==24 else d/'F4Uniform512_25.png',d/f'{g}_omit_{j}.png',d/f'{g}_{j}.png',reference(r,j)]
            for a,p in enumerate([reference(r,0),photos[0],photos[3],photos[4]]):
                im=Image.open(p).convert('RGB')
                if a in (1,2):ImageDraw.Draw(im).rectangle((x,0,x1-1,319),outline='#ff1028' if a==1 else '#0cda50',width=3)
                overview.paste(im.resize((400,250),Image.Resampling.LANCZOS),(2+404*a,41+i*256))
            label(strips,49,182+i*331,names[r['n']],19)
            label(strips,49,211+i*331,f"{(r['angle'] if j==24 else other['angle']):.2f}°",17)
            for a,p in enumerate(photos):
                im=Image.open(p).convert('RGB').crop(box)
                ImageDraw.Draw(im).rectangle((0,0,119,319),outline='#ed1736',width=2)
                strips.paste(im,(134+a*204,44+i*331))
        if j==24:label(strips,557,1038,'¹ 视频末帧比实拍多转约 0.42°，其余四列使用相同相机。',17)
        overview.save(out/f'main{j}.jpg',quality=92,subsampling=0)
        strips.save(out/f'edge{j}.jpg',quality=93,subsampling=0)
    # Previously locked detail crops
    im=Image.new('RGB',(1280,715),'white')
    for i,t in enumerate(['Flash3D','点云引导视频（约 +0.42°）','补充后 3DGS','同机位实拍']):label(im,160+i*320,23,t,20)
    for i,r in enumerate(cases()):
        d=base/r['scene']
        x,y=regions[r['n']]
        for a,p in enumerate([d/'W_24.png',prev/d.name/'sweep/video/24.png',d/f'{g}_24.png',reference(r,24)]):
            tile=Image.open(p).convert('RGB').crop((x,y,x+160,y+110)).resize((312,215),Image.Resampling.BICUBIC)
            ImageDraw.Draw(tile).rectangle((0,0,311,214),outline='#ef1924',width=2)
            im.paste(tile,(4+320*a,44+i*224))
    im.save(out/'detail.jpg',quality=94,subsampling=0)
if __name__=='__main__':
    for g in sys.argv[1:]:panel(g)

