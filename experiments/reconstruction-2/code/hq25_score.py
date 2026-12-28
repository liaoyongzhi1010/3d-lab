"""Only this offline evaluation reads the previously sealed photographs."""
from hq25_render import root,base,prev,rows,sys,json,np,digest,Image,Path
from hq25_post import center,pack
from region500_metrics import read,dump,load,cuts,torch,lpips
from detail20_score import table
from detail20_plates import names,font
from key20_summary import contour,dist
from PIL import ImageDraw
import csv
dir=base/'audit'
dir.mkdir(exist_ok=True)
def getimages(r):
    k=r['scene']
    d=base/k
    orig=prev/k
    assert (d/'post/ready.json').exists()
    saved=next(m for m in load(prev/'provenance.csv') if m['scene']==k)
    assert saved['gt_sha']==digest(orig/'GT.png')
    assert saved['video_sha']==digest(orig/'sweep/video/24.png')
    imgs={key:read(d/'post'/(key+'.png')) for key in ['render','raw','color','fixed','gated']}
    imgs.update(source=read(orig/'sweep/source.png'),GT=read(orig/'GT.png'),old=read(orig/'sweep/video/24.png'),W=read(orig/'W.png'))
    return imgs
def panel(r,imgs):
    x,y,n=r['x'],r['y'],r['n']
    canvas=Image.new('RGB',(2088,978),'white')
    draw=ImageDraw.Draw(canvas)
    def label(x,y,text,size=26,c='#1d354a',a='lt'):
        draw.text((x,y),text,font=font(size),fill=c,anchor=a)
    label(14,12,f"{n:03d}    {names[n]}     /     {r['angle']:.2f}°     第 24 帧",31)
    label(2074,16,'原始生成结果    ·    无校色、无融合',26,'#3c5c6b','rt')
    for i,(g,t) in enumerate([('source','真实输入'),('render','Flash3D 高斯引导'),('raw','ViewCrafter 1024'),('GT','同机位实拍')]):
        l=8+520*i
        canvas.paste(Image.fromarray(imgs[g]),(l,69))
        if i>0:draw.rectangle((l+x,69+y,l+x+159,69+y+119),outline='#f02020',width=4)
        label(l+256,402,t,28,a='mt')
    label(10,468,'固定红框局部',25)
    for j,(g,t) in enumerate([('render','高斯引导'),('old','旧版 512 · 相邻机位'),('raw','新版 1024 · 同机位'),('GT','实拍')]):
        l=8+520*j
        canvas.paste(Image.fromarray(imgs[g]).crop((x,y,x+160,y+120)).resize((504,378),Image.Resampling.LANCZOS),(l+4,510))
        label(l+256,904,t,27,a='mt')
    label(12,948,'原始 1024×576 输出按相机内参裁至公共视场。旧版 512 末帧比目标多走半个合成步长。',19,'#426071')
    canvas.save(dir/f'{n:03d}.jpg',quality=96,subsampling=0)
    canvas.resize((1400,656),Image.Resampling.LANCZOS).save(dir/f'{n:03d}_small.jpg',quality=95,subsampling=0)
def grid(selected,mode):
    groups={'raw':[('render','Flash3D 引导'),('old','旧版 512 · 相邻机位'),('raw','新版 1024 · 同机位'),('GT','同机位实拍')],
      'crop':[('render','Flash3D 引导'),('raw','1024 原始生成'),('color','可见区校色'),('gated','置信度融合 · 二维'),('GT','同机位实拍')],
      'timeline':[('p8','第 8 帧 · 约 6.7°'),('p16','第 16 帧 · 约 13.3°'),('p21','第 21 帧 · 约 17.5°'),('raw','第 24 帧 · 约 20°'),('GT','同机位实拍')]}[mode]
    w=368 if mode=='raw' else 304
    h=round(w*(.75 if mode=='crop' else .625))
    pitch=h+38
    canvas=Image.new('RGB',((w+7)*len(groups)+17,100+pitch*len(selected)),'white')
    draw=ImageDraw.Draw(canvas)
    def label(x,y,text,size=19,a='lt'):
        draw.text((x,y),text,font=font(size),fill='#19364e',anchor=a)
    label(12,10,{'raw':'同机位核验    /    新版为原始视频帧，无后处理','crop':'固定区域细节    /    最右列为真实参考','timeline':'生成轨迹    /    最右两列在同一机位'}[mode],26)
    for i,(g,t) in enumerate(groups):label(12+(w+7)*i+w/2,49,t,21,'mt')
    for j,r in enumerate(selected):
        x,y=r['x'],r['y']
        v=84+j*pitch
        imgs=getimages(r)
        label(12,v,f"{r['n']:03d}   {names[r['n']]}    {r['angle']:.2f}°")
        for i,(g,t) in enumerate(groups):
            l,u=12+(w+7)*i,v+28
            img=Image.fromarray(pack(center(base/r['scene']/'video'/(g[1:]+'.png' if len(g)==3 else '08.png'))) if g.startswith('p') else imgs[g])
            if mode=='crop':img=img.crop((x,y,x+160,y+120))
            canvas.paste(img.resize((w,h),Image.Resampling.LANCZOS),(l,u))
            if mode=='raw':
                draw.rectangle((l+round(x*w/512),u+round(y*h/320),l+round((x+159)*w/512),u+round((y+119)*h/320)),outline='#f12225',width=3)
    canvas.save(dir/(mode+'.jpg'),quality=96,subsampling=0)
@torch.no_grad()
def evaluate(r):
    k,n=r['scene'],r['n']
    imgs=getimages(r)
    panel(r,imgs)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    spatial=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).cpu().eval()
    a=np.load(prev/k/'mask.npz')
    areas={g:a[g] for g in ['visible','unseen','edge']}
    areas.update(full=np.ones_like(a['unseen'],bool))
    gt=imgs['GT']
    e0=contour(imgs['W'])
    m=areas['unseen']&(dist(e0)>2)
    target=contour(gt)
    missing=m&target
    result=[]
    for name in ['W','render','old','raw','color','fixed','gated']:
        val=imgs[name]
        edge=contour(val)
        extra=m&edge
        matches=int((missing&(dist(edge)<=2)).sum())
        wrong=int((extra&(dist(target)>2)).sum())
        for q in table(base,name,val,gt,areas,net,spatial):
            zone=areas[q['region']]
            diff=(val.astype(float)-gt)/255
            result.append(dict(n=n,scene=k,angle=r['angle'],**q,mae=np.abs(diff)[zone].mean(),bias=diff[zone].mean(),clip=(val[zone]>=253).mean(),
                unseen_missing=int(missing.sum()),unseen_found_new=matches,unseen_new_edges=int(extra.sum()),unseen_unmatched_new=wrong,unseen_hit_rate=matches/max(1,int(missing.sum())),unseen_unmatched_per_10k=10000*wrong/max(1,areas['unseen'].sum())))
    dump(dir/f'{n:03d}.csv',result)
    for q in result:
        if q['region']=='unseen':print(n,q['group'],*[round(float(q[m]),4) for m in ['psnr','ssim','lpips','mae','f1']],flush=True)
def summary():
    rec=[];perf=[]
    for r in rows:
        k,n=r['scene'],r['n']
        part=load(dir/f'{n:03d}.csv')
        assert len(part)==28
        rec.extend(part)
        d=base/k
        meta=json.loads((d/'video/complete.json').read_text())
        cond=json.loads((d/'condition.json').read_text())
        calib=json.loads((d/'post/ready.json').read_text())
        assert meta['inputs']==cond['input_hash'] and meta['pose']==cond['pose_sha']
        perf.append(dict(n=n,scene=k,angle=r['angle'],render_s=cond['seconds'],render_MiB=cond['peak_alloc_MiB'],video_s=meta['seconds'],video_MiB=meta['peak_MiB'],reserve_MiB=meta['reserved_MiB'],post_s=calib['seconds'],
                         source_check=cond['source_error_255'],W_check=cond['check_W_255'],inputs=meta['inputs'],video=meta['sha'],camera=meta['pose'],weight=meta['checkpoint'],**meta['version']))
    dump(dir/'scenes.csv',rec)
    dump(dir/'runtime.csv',perf)
    scores=[]
    for key,part in cuts(rec,['region','group']):
        assert len(part)==6
        scores.append(dict(**key,n=6,**{s:np.mean([float(v[s]) for v in part]) for s in ['psnr','ssim','lpips','mae','bias','clip','precision','recall','f1','unseen_hit_rate','unseen_unmatched_per_10k']}))
    dump(dir/'macro.csv',scores)
    for name in ['raw','crop','timeline']:grid(rows,name)
    print('Summary complete',flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='summary':summary()
    else:evaluate(next(r for r in rows if str(r['n'])==sys.argv[1]))
