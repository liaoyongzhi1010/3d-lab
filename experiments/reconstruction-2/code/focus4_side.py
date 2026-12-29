"""UAR-style source-to-novel comparison. Fixed edge chosen only from frozen coverage."""
from stretch3_fig import *
from focus4_fig import figure
def edgebox(r):
    m=np.load(base/r['scene']/'24.npz')['reg']==2
    left=m[:,:256].sum()>m[:,256:].sum()
    return (0 if left else 392),0,(120 if left else 512),320
def make(g,j):
    out=base/g
    out.mkdir(exist_ok=True)
    overview=Image.new('RGB',(1632,824),'white')
    cols=['真实输入','Flash3D','补充后 3DGS','同机位实拍']
    details=Image.new('RGB',(1140,1071),'white')
    for i,t in enumerate(cols):label(overview,204+i*408,23,t,24)
    for i,t in enumerate(['Flash3D','生成末帧' if j==24 else '视频等权','移除新增点','补充后 3DGS','同机位实拍']):label(details,193+i*206,21,t,20)
    for b,r in enumerate(cases()):
        d,src,old,K,T,other=setup(r)
        files=[d/f'W_{j}.png',d/'Video.png' if j==24 else d/f'Uniform_{j}.png',d/f'{g}_omit_{j}.png',d/f'{g}_{j}.png',reference(r,j)]
        xxx=edgebox(r)
        for a,p in enumerate([reference(r,0),files[0],files[3],files[4]]):
            im=Image.open(p).convert('RGB')
            if a in (1,2):
                x,y,x1,y1=xxx
                ImageDraw.Draw(im).rectangle([x,y,x1-1,y1-1],outline='#ff1313' if a==1 else '#00bc69',width=3)
            overview.paste(im.resize((400,250),Image.Resampling.LANCZOS),(4+a*408,46+b*259))
        label(details,49,185+b*344,names[r['n']],18)
        label(details,49,214+b*344,f"{(r['angle'] if j==24 else other['angle']):.2f}°",17)
        for a,p in enumerate(files):
            im=Image.open(p).convert('RGB').crop(xxx)
            ImageDraw.Draw(im).rectangle([0,0,119,319],outline='#ef1c27',width=2)
            details.paste(im,(133+206*a,45+344*b))
    overview.save(out/f'overview{j}.jpg',quality=92,subsampling=0)
    details.save(out/f'sides{j}.jpg',quality=95,subsampling=0)
if __name__=='__main__':
    for name in sys.argv[1:]:
        for j in (24,25):make(name,j)

