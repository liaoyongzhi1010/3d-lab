"""UAR-like four-panel layout, fixed geometry-only boxes and true renders only."""
from key20_data import *
from PIL import Image,ImageDraw,ImageFont
from region500_metrics import dump
from extend_report import box
fontfile=str(root/'cache/priqa/sc.ttf')
pics=base/'plates'
pics.mkdir(exist_ok=True)
def read(p):return Image.open(p).convert('RGB')
def panel(r,test,method,inner=False,compact=False,special=''):
    k,b,d,a,gen,held=f.paths(r['n'],test)
    folder=base/k
    i=held[-1] if inner else r['frame']
    num=r['n'] if special else idx(test).index(r['n'])+1
    if special=='extra':folder=folder/'second'
    angle=np.degrees(np.arccos(np.clip((np.trace(a['T'][i,:3,:3])-1)/2,-1,1))) if inner else r['angle']
    mask=np.load(out/k/'masks'/f'{i:02}.npz' if inner else folder/'mask.npz')['unseen']
    x,y=box(mask)
    if special and special!='extra':x,y={4:(0,58),12:(0,122),13:(0,64),8:(352,124),16:(320,200),0:(0,126)}[num]
    gt=root/'data/evaluation'/b.parent.name/k/f'{i:02}.png' if inner else root/'results/single15/review'/k/'GT.png' if test else folder/'GT.png'
    labels=['首帧输入','Flash3D','本文方法' if method==primary else ('分区增密' if method=='Key' else method),'同机位实拍']
    name=(special or ('test' if test else 'dev'))+f'_{num:02}_'+('inner' if inner else 'outer')+'_'+method
    def file(g):
        if not inner:return folder/(g+'.png')
        if g=='W':return out/k/'W'/f'{i:02}.png'
        return folder/(g+f'_{i}.png')
    files=[out/k/'wide.png',file('W'),file(method),gt]
    page=Image.new('RGB',(2112,445 if compact else 905),'white')
    pen=ImageDraw.Draw(page)
    def txt(x,y,s,size=27,col='#18324b',anchor='lt'):
        pen.text((x,y),s,font=ImageFont.truetype(fontfile,size),fill=col,anchor=anchor)
    txt(12,10,({'extra':'结构组复核','fresh':'结构组'}.get(special,'原十景复核' if test else '开发集'))+f'    {num:02}      {angle:.2f}°      实拍帧 {i}      首帧未覆盖 {mask.mean():.1%}',28)
    for j,s in enumerate(labels):
        l=12+524*j
        im=read(files[j])
        page.paste(im if j else im.resize((512,288),Image.Resampling.LANCZOS),(l,57 if j else 73))
        pen.rectangle((l,57 if j else 73,l+511,376 if j else 360),outline='#192024',width=2)
        if j in [1,2]:
            pen.rectangle((l+x,57+y,l+x+159,57+y+119),outline='#f02012' if j==1 else '#49fe0b',width=5)
        txt(l+256,394,s,32,anchor='mt')
    if not compact:
        j0=round(23.5*(angle/next(q['angle'] for q in sel() if q['n']==num))) if special else round(23.5*(angle/r['angle']))
        j0=min(24,max(1,j0))
        for j,(p,label) in enumerate([(base/k/'sweep/video'/f'{j0:02}.png',f'视频第 {j0} 号机位（近似角度）'),(file('Uniform'),'等权优化'),(file(method),'优化后三维渲染'),(gt,'实拍')]):
            l=12+j*524
            txt(l+256,482,label,27,anchor='mt')
            page.paste(read(p).crop((x,y,x+160,y+120)).resize((464,348),Image.Resampling.LANCZOS),(l+24,530))
    if compact:name+='_strip'
    page.save(pics/(name+'.jpg'),quality=96,subsampling=0)
    page.resize((1350,round(page.height*1350/page.width)),Image.Resampling.LANCZOS).save(pics/(name+'_sm.jpg'),quality=93)
    return dict(scene=k,group=method,frame=i,degree=float(angle),x=x,y=y,pixels=int(mask.sum()),name=name,split=special or ('test' if test else 'dev'),
                baseline_sha=hashlib.sha256(files[1].read_bytes()).hexdigest(),render_sha=hashlib.sha256(files[2].read_bytes()).hexdigest(),ref_sha=hashlib.sha256(gt.read_bytes()).hexdigest())
from key20_ref import sel,secondary,paths,patch
def build(split,g):
    test=split=='test'
    special=split if split in ['fresh','extra'] else ''
    track=sel() if special=='fresh' else secondary() if special else rows(test)
    items=[]
    with patch.object(f,'paths',paths if special else f.paths):
        for r in track:
            for compact in (False,True):
                row=panel(r,test,g,False,compact,special)
                if not compact:items.append(row)
    dump(base/('album_'+split+'_'+g+'.csv'),items)
if __name__=='__main__':
    primary=sys.argv[1]
    for split in sys.argv[2:]:
        for g in [primary,'Key']:build(split,g)

