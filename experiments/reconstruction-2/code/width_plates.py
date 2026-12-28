"""Report identical geometry-selected crops. Third column is always a 3DGS render."""
from width_source import padded
assert padded
import json,csv,sys,hashlib,numpy as np
from width_eval import rep,out,idx,f,path,region,camera,reset_dev,Image,ImageFont,ImageDraw,dump
from width_model import getlock
from extend_report import box
from prepare import root
fontfile=str(root/'cache/priqa/sc.ttf')
def plate(n,num,test,method,outer=False):
    if not test:reset_dev()
    k,b,d,a,gen,held=f.paths(n,test)
    loc=out/k
    blind=outer=='blind'
    if blind:
        import width_blind as bl
        ex=[r for r in bl.selected() if r['n']==n]
        if not ex:return
        i=ex[0]['frame']
        T=np.array(ex[0]['T'])
    elif outer:
        ex=camera(k,test)
        if not ex:return
        i,K,T=ex[0]
    else:i=held[-1];T=a['T'][i]
    assert i not in gen
    gt=root/'results/single15/review'/k/'GT.png' if outer else root/'data/evaluation'/b.parent.name/k/f'{i:02}.png'
    if not blind:m=np.load(loc/'masks'/f'{i:02}.npz')
    if blind:
        gt=loc/'hidden18/GT.png'
        m=np.load(loc/'hidden18/mask.npz')
    x,y=map(int,box(m['unseen']))
    assert 0<=x<=352 and 0<=y<=200
    roi=(x,y,x+160,y+120)
    def img(g):return loc/'hidden18'/(g+'.png') if blind else path(b,loc,g,i,test)
    files=[loc/'wide.png',img('W'),img(method),gt]
    view='blind18' if blind else 'outer' if outer else 'inner' if test else 'dev'
    label={'blind18':'补充核验','dev':'开发','inner':'内插','outer':'外推'}[view]
    angle=float(np.degrees(np.arccos(np.clip((np.trace(T[:3,:3])-1)/2,-1,1))))
    tag=f'{view}_{num:02}_{method}'
    page=Image.new('RGB',(2112,823),'white')
    pen=ImageDraw.Draw(page)
    def txt(x,y,s,size=26,col='#18324b'):
        pen.text((x,y),s,font=ImageFont.truetype(fontfile,size),fill=col)
    support=int(m['support'].sum()) if not blind else 0
    txt(15,4,f'{label}    {num:02}      {angle:.2f}°      实拍机位 {i}      首帧未覆盖 {m["unseen"].mean():.1%}      未覆盖区域按原图深度估计',29)
    for j,s in enumerate(['输入首帧','Flash3D','分区优化  '+method,'同机位实拍']):
        l=15+524*j
        txt(l,59,s)
        im=Image.open(files[j]).convert('RGB')
        if j==0:
            page.paste(im.resize((510,287),Image.Resampling.LANCZOS),(l,119))
        else:
            page.paste(im,(l,101))
            pen.rectangle((l+x,101+y,l+x+159,101+y+119),outline=['','#ec3330','#47ce28','#e7a63d'][j],width=4)
    labels=['Flash3D','视频等权','分区优化  '+method,'同机位实拍']
    for j,g in enumerate(['W','Equal',method,'GT']):
        l=15+524*j
        txt(l,440,labels[j]+'    局部')
        im=Image.open(gt if g=='GT' else img(g)).convert('RGB')
        page.paste(im.crop(roi).resize((432,324),Image.Resampling.LANCZOS),(l+40,481))
    p=rep/'plates'
    p.mkdir(exist_ok=True)
    page.save(p/(tag+'.jpg'),quality=96,subsampling=0)
    page.resize((1320,514),Image.Resampling.LANCZOS).save(p/(tag+'_sm.jpg'),quality=92)
    return dict(num=num,scene=k,view=view,frame=i,deg=angle,x=x,y=y,method=method,
                support=support if not blind else '',unseen=m['unseen'].sum(),original=m['original'].sum(),
                initial_sha=hashlib.sha256(files[1].read_bytes()).hexdigest(),ours_sha=hashlib.sha256(files[2].read_bytes()).hexdigest(),
                gt_sha=hashlib.sha256(gt.read_bytes()).hexdigest())
if __name__=='__main__':
    if sys.argv[1]=='sample':plate(4,1,False,'Safe')
    else:
        cfg=getlock()
        test=sys.argv[1]!='dev'
        rows=[]
        for num,n in enumerate(idx(test),1):
            for outer in (['blind'] if sys.argv[1]=='blind' else [False,True] if test else [False]):
                r=plate(n,num,test,cfg['primary'],outer)
                if r:rows.append(r)
        dump(rep/('plates_'+sys.argv[1]+'.csv'),rows)
