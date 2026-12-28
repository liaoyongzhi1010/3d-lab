"""Evaluation on A6000 host. All reference RGB stays out of the fitting process."""
from detail20_lift import rows,base,devrows,files
from region500_metrics import read,lpips,torch,tensor,structural_similarity,dump,cuts,np,sys,json
import key20_summary as ks
from PIL import Image, ImageDraw, ImageFont
def table(folder,g,im,ref,masks,net,spatial):
    x,y=tensor(im),tensor(ref)
    mp=spatial(x,y)[0,0].numpy()
    s,ss=structural_similarity(ref,im,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
    err=np.square(im.astype(float)-ref).mean(2)
    for reg,m in masks.items():
        if m.sum()==0:continue
        yield dict(group=g,region=reg,pixels=int(m.sum()),psnr=10*np.log10(255**2/max(1e-10,err[m].mean())),ssim=s if reg=='full' else ss[m].mean(),
                   lpips=net(x,y).item() if reg=='full' else float(mp[m].mean()),**ks.stats(ref,im,m))
def sheet(out,frames,title):
    tags=list(frames[0])
    w=256;h=160
    sheet=Image.new('RGB',(w*len(tags),h*len(frames)+26),'white')
    draw=ImageDraw.Draw(sheet)
    for j,k in enumerate(tags):
        draw.text((j*w+4,1),k,fill='black',font=ImageFont.truetype('cache/priqa/sc.ttf',18))
        for i,z in enumerate(frames):
            sheet.paste(Image.open(z[k]).convert('RGB').resize((w,h),Image.Resampling.LANCZOS),(j*w,26+h*i))
    sheet.save(out/(title+'_sheet.jpg'),quality=92)
@torch.no_grad()
def evaluate(title,dev,groups,examples=None,extra=False):
    torch.set_num_threads(3)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    spatial=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).cpu().eval()
    records=[];frames=[]
    for r in (devrows() if dev else rows()):
        k=r['scene']
        old,loc,b=files(r,dev)
        if extra:old=b=b/'second'
        ref=old/'GT.png'
        gt=read(ref)
        mask=np.load(old/'mask.npz')
        masks={'full':np.ones(gt.shape[:2],bool)}
        masks.update({j:mask[j] for j in ['unseen','original','visible','edge']})
        if not dev and not extra:
            box=np.zeros_like(masks['full'])
            box[r['y']:r['y']+120,r['x']:r['x']+160]=True
            masks['box']=box
        frames.append(dict({'W':b/'W.png','Video':(base if not dev else base.parent/'key20')/k/'sweep/video/24.png'},**{g:b/(g+'.png') for g in examples},GT=ref))
        for g in groups:
            for rec in table(b,g,read(b/(g+'.png')),gt,masks,net,spatial):
                records.append(dict(scene=k,n=r['n'],view='outer',**rec))
            if not dev and not extra:
                source=read(old/'sweep/source.png')
                for rec in table(b,g,read(b/(g+'_0.png')),source,{'full':masks['full']},net,spatial):
                    records.append(dict(scene=k,n=r['n'],view='source',**rec))
        print(k,flush=True)
    macro=[dict(**key,n=len(rr),**{m:np.mean([r[m] for r in rr]) for m in ['psnr','ssim','lpips','f1','precision','recall','unsupported']}) for key,rr in cuts(records,['view','region','group'])]
    dump(base/(title+'_scenes.csv'),records)
    dump(base/(title+'_macro.csv'),macro)
    sheet(base,frames,title)
    for row in macro:
        if row['region']=='unseen':print(row['group'],*[round(row[m],5) for m in ['psnr','ssim','lpips','f1']])
if __name__=='__main__':
    if sys.argv[1]=='pilot':evaluate('pilot',True,['W','Uniform','Plane','Ray','Direct','Bound','Soft','Band','Low','Coherent'],['Uniform','Plane','Bound','Direct'])

