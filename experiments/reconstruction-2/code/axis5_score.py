"""Evaluate frozen regions and old splat contribution only after intervention."""
from axis5_probe import folder
from stretch3_score import *
from stretch3_fig import label,ImageDraw
methods=['W','F4Uniform512','F4Core','F4CoreShrink','F4Complete','F4CompleteShrink']
@torch.no_grad()
def run():
    torch.set_num_threads(3)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    sp=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).cpu().eval()
    rec=[];diag=[];stats=[]
    plate=Image.new('RGB',(1552,763),'white')
    for i,t in enumerate(['初始 Flash3D','旧长轴高斯贡献','补点后','补点后收缩旧长轴','同机位实拍']):
        label(plate,158+309*i,23,t,20)
    for i,r in enumerate(cases()):
        d,src,old,K,T,other=setup(r)
        out=folder/d.name
        stats.append(json.loads((out/'check.json').read_text()))
        for j,view in [(25,'held18'),(24,'end20'),(0,'source')]:
            ref=read(reference(r,j))
            m=masks(r,j)
            before,added=np.load(out/f'F4Complete_contrib{j}.npy')
            after,new=np.load(out/f'F4Complete_after{j}.npy')
            if j:
                seen=np.load(out/f'seen_{j}.npy')
                m.update(seen=seen,not_seen=~seen)
            for region,q in m.items():
                diag.append(dict(n=r['n'],view=view,region=region,pixels=int(q.sum()),share=q.mean(),old=before[q].mean(),old_after=after[q].mean(),added=added[q].mean(),added_after=new[q].mean(),old_gt10=(before[q]>.1).mean()))
            frames={}
            for g in methods:
                path=(out if g.endswith('Shrink') else d)/f'{g}_{j}.png'
                frames[g]=read(path)
                for z in table(out,g,frames[g],ref,m,net,sp):
                    rec.append(dict(n=r['n'],scene=d.name,view=view,**z))
            if j==25:
                heat=np.uint8(255*np.clip(before,0,1)**.5)
                heat=cv2.applyColorMap(heat,cv2.COLORMAP_INFERNO)[:,:,::-1]
                xx,yy=regions[r['n']]
                for a,rgb in enumerate([frames['W'],heat,frames['F4Complete'],frames['F4CompleteShrink'],ref]):
                    crop=Image.fromarray(rgb).crop((xx,yy,xx+160,yy+110)).resize((300,206),Image.Resampling.BICUBIC)
                    ImageDraw.Draw(crop).rectangle([0,0,299,205],outline='#f22739',width=2)
                    plate.paste(crop,(8+309*a,48+232*i))
        print('scored',r['n'])
    label(plate,776,742,'约 18° 留出视角   /   亮色表示候选旧高斯的渲染贡献更高（平方根显示）   /   红框沿用 20° 坐标',17)
    plate.save(folder/'plate.jpg',quality=93,subsampling=0)
    dump(folder/'scores.csv',rec)
    dump(folder/'contribution.csv',diag)
    dump(folder/'counts.csv',stats)
    means=[]
    for k,rows in cuts(rec,['view','region','group']):
        assert len(rows)==3
        means.append(dict(**k,scenes=3,**{t:round(float(np.mean([z[t] for z in rows])),7) for t in ['psnr','ssim','lpips']}))
    dump(folder/'means.csv',means)
if __name__=='__main__':run()
