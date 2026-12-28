"""Descriptive examples only. Keep the six predefined boxes in the primary gallery."""
from hq25_score import *
from key20_summary import stats
from skimage.metrics import structural_similarity
def show(n,title,regions):
    r=next(x for x in rows if x['n']==n)
    v=getimages(r)
    canvas=Image.new('RGB',(1516,405+370*len(regions)),'white')
    draw=ImageDraw.Draw(canvas)
    def label(x,y,s,size=23,a='lt'):
        draw.text((x,y),s,font=font(size),fill='#183850',anchor=a)
    label(16,10,title+'    /    '+format(r['angle'],'.2f')+'°',28)
    label(1500,12,'观察性补充图 · 不替换原评测框',23,'rt')
    scores=[]
    for i,(tag,t) in enumerate([('render','Flash3D 高斯渲染'),('raw','1024 原始视频帧'),('GT','同机位实拍')]):
        f=Image.fromarray(v[tag])
        l=i*501+13
        u=78
        label(l+244,45,t,23,'mt')
        canvas.paste(f.resize((488,305),Image.Resampling.LANCZOS),(l,u))
        for j,(x,y,name) in enumerate(regions):
            color=['#e32128','#bd2138'][j]
            draw.rectangle((l+round(x*488/512),u+round(y*488/512),l+round((x+159)*488/512),u+round((y+109)*488/512)),outline=color,width=3)
            top=398+370*j
            if i==0:label(14,top,name,21)
            canvas.paste(f.crop((x,y,x+160,y+110)).resize((480,330),Image.Resampling.LANCZOS),(l+4,top+30))
            m=np.zeros(v[tag].shape[:2],bool)
            m[y:y+110,x:x+160]=True
            if tag!='GT':
                x1,x2=[a[y:y+110,x:x+160] for a in [v[tag],v['GT']]]
                scores.append(dict(n=n,x=x,y=y,group=tag,psnr=10*np.log10(255**2/np.square(x1.astype(float)-x2).mean()),
                    ssim=structural_similarity(x1,x2,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False),**stats(v['GT'],v[tag],m)))
    canvas.save(dir/f'extra{n}.jpg',quality=96,subsampling=0)
    dump(dir/f'extra{n}.csv',scores)
    print(scores)
if __name__=='__main__':
    show(38,'红木厨房     同一帧的两处拉伸',[(41,74,'左侧厨电与台面    /    首帧已提供部分形状'),(352,54,'右侧柜门    /    新显露的部分仍然模糊')])
