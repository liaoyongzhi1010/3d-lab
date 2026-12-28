"""Secondary, manually chosen crops to illustrate the difference between detail and completion."""
from hq25_score import *
from key20_summary import stats
from skimage.metrics import structural_similarity
def main():
    crops=[(13,328,204,'厨房侧窗 · 吧台与凳子'),(30,74,4,'木质旋梯 · 上段扶手与竖杆'),(38,41,74,'红木厨房 · 左侧厨电')]
    panel=Image.new('RGB',(1404,1174),'white')
    draw=ImageDraw.Draw(panel)
    def title(x,y,s,n=22,anchor='lt'):
        draw.text((x,y),s,font=font(n),fill='#1c3b55',anchor=anchor)
    title(10,7,'局部细节复核    /    看过结果后选取的说明性区域',26)
    report=[]
    for j,(n,x,y,t) in enumerate(crops):
        r=next(r for r in rows if r['n']==n)
        imgs=getimages(r)
        sl=np.s_[y:y+110,x:x+160]
        mask=np.zeros((320,512),bool)
        mask[sl]=True
        q=np.load(prev/r['scene']/'mask.npz')
        area=q['unseen'][sl].mean()
        observed=q['visible'][sl].mean()
        top=92+j*358
        title(10,top,f"{n:03d}   {t}     {r['angle']:.2f}°       红框内未覆盖像素 {area:.1%}",20)
        for i,(g,s) in enumerate([('render','Flash3D 引导'),('raw','1024 原始生成'),('GT','同机位实拍')]):
            left=i*464+11
            if j==0:title(left+224,52,s,24,'mt')
            img=Image.fromarray(imgs[g][sl]).resize((448,308),Image.Resampling.LANCZOS)
            panel.paste(img,(left,top+31))
            draw.rectangle((left,top+31,left+447,top+338),outline='#c72629',width=2)
            if g!='GT':
                a,b=imgs[g][sl],imgs['GT'][sl]
                report.append(dict(n=n,x=x,y=y,w=160,h=110,group=g,uncovered=area,observed=observed,psnr=10*np.log10(255**2/np.square(a.astype(float)-b).mean()),
                  ssim=structural_similarity(a,b,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False),**stats(imgs['GT'],imgs[g],mask)))
    panel.save(dir/'local.jpg',quality=96,subsampling=0)
    dump(dir/'local.csv',report)
if __name__=='__main__':main()
