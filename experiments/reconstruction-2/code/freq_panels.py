"""Render unaltered A6000 outputs in matched boxes and audit real edge matches."""
from freq_review import rep, groups, rows, config, idx, f, json, np, cv2, Image, dump, load
from single_album import region, fnt
from PIL import ImageDraw, ImageFont
from region500_metrics import cuts
import hashlib,sys
cv2.setNumThreads(1)
dest=rep/'plates'
dest.mkdir(exist_ok=True)
def edges(images,m):
    inside=cv2.erode(np.uint8(m),np.ones((5,5),np.uint8)).astype(bool)
    def edge(im):return cv2.Canny(np.asarray(im.convert('L')),40,90,L2gradient=True).astype(bool)&inside
    def near(a):return cv2.distanceTransform(np.uint8(~a),cv2.DIST_L2,5)<=2
    gt=edge(images['GT'])
    for g,im in images.items():
        if g=='GT':continue
        pred=edge(im)
        good=(pred&near(gt)).sum()
        miss=(pred&~near(gt)).sum()
        recall=(gt&near(pred)).sum()/max(1,gt.sum())
        precision=good/max(1,pred.sum())
        yield dict(group=g,precision=precision,recall=recall,f1=2*precision*recall/max(1e-12,precision+recall),
                   matched=good,unmatched=miss,gt_edges=gt.sum())
def panel(items,name,main,title):
    page=Image.new('RGB',(2144,100+360*len(items)),'white')
    pen=ImageDraw.Draw(page)
    for c,t in enumerate(['Input View','Flash3D',title,'Ground Truth']):
        pen.text((274+534*c,42),t,fill='#182d41',font=fnt,anchor='mm')
    for row,(ind,r,b,images,m) in enumerate(items):
        y=82+row*360
        x0,y0,x1,y1=region(m)
        for c,im in enumerate([Image.open(b/'source.png'),images['A'],images[main],images['GT']]):
            x=14+534*c
            page.paste(im,(x,y))
            pen.rectangle((x-1,y-1,x+512,y+320),outline='#17212b',width=2)
            if c==1 or c==2:
                pen.rectangle((x+x0,y+y0,x+x1,y+y1),outline='#ed1515' if c==1 else '#49d600',width=5)
        pen.text((16,y+323),f"{ind:02}     {r['angle']:.2f}°     frame {r['frame']}     newly exposed interior {m.mean():.1%}",font=fnt.font_variant(size=21),fill='#294657')
    page.save(dest/(name+'.jpg'),quality=96,subsampling=0)
    page.resize((1230,round(page.height*1230/2144)),Image.Resampling.LANCZOS).save(dest/(name+'-preview.jpg'),quality=92)
def run():
    stats=[]
    records=[]
    for view in ['outer','recheck']:
        pages=[]
        cams={r['n']:r for r in rows()}
        for num,n in enumerate(idx(True),1):
            k,b,d,a,gen,held=f.paths(n,True)
            if view=='outer' and n not in cams:continue
            for i in ([cams[n]['frame']] if view=='outer' else held):
                if view=='outer':
                    r=cams[n]
                    folder=rep/k
                    def path(g):return folder/(g+'.png')
                else:
                    folder=d
                    r=dict(frame=i,angle=np.degrees(np.arccos(np.clip((np.trace(a['T'][i,:3,:3])-1)/2,-1,1))))
                    def path(g):
                        base=f.root/'data/evaluation/single15'/k if g=='GT' else b/'A' if g=='A' else b/'single'/g
                        return base/f'{i:02}.png'
                m=np.load(folder/f'{i:02}.npz')['new']
                images={g:Image.open(path(g)).convert('RGB') for g in groups()+['GT']}
                assert all(im.size==(512,320) for im in images.values())
                stats.extend(dict(view=view,scene=k,frame=i,**x) for x in edges(images,m))
                if view=='outer' or i==held[-1]:
                    pages.append((num,r,b,images,m))
                    records.append(dict(id=num,scene=k,view=view,frame=i,angle=r['angle'],pixels=m.sum(),box=region(m),
                                        **{g:hashlib.sha256(path(g).read_bytes()).hexdigest() for g in images}))
        for j in range(0,len(pages),3):
            for g,title,prefix in [(config()['primary'],'Detail',''),('KTarget_60','T','T-'),('KHalf_60','K','K-'),('B_60','Video equal','B-')]:
                panel(pages[j:j+3],prefix+view+str(j//3+1),g,title)
    dump(rep/'edges.csv',stats)
    dump(rep/'plates.csv',records)
    def mean(rs):return {k:np.mean([r[k] for r in rs]) for k in ['precision','recall','f1','matched','unmatched','gt_edges']}
    byscene=[dict(**key,**mean(rs)) for key,rs in cuts(stats,['view','group','scene'])]
    dump(rep/'edge_macro.csv',[dict(**key,scenes=len(rs),**mean(rs)) for key,rs in cuts(byscene,['view','group'])])
if __name__=='__main__':run()
