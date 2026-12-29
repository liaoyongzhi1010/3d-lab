"""Offline only. No reference images or scores flow back to the optimizer."""
from signal6_maps import dest,weight
from stretch3_score import *
from stretch3_fig import label,ImageDraw
from scipy.stats import spearmanr

def reliability(out):
    rows=[]
    for r in cases():
        d,src,old,K,T,other=setup(r)
        m=np.load(dest/d.name/'monitor.npy').astype('f')
        ref=read(reference(r,24)).astype('f')/255.
        err=np.abs(center(old/'video'/'24.png')-ref).mean(2)
        for zone,mask,conf in [('covered',(m[0]==1)&(m[1]==0),m[2]),('unseen',(m[0]==0)&(m[1]==0),m[3])]:
            x,y=conf[mask],err[mask]
            lo,hi=np.quantile(x,[.25,.75])
            rows.append(dict(n=r['n'],zone=zone,pixels=len(x),q25=lo,q75=hi,low_count=(x<=lo).sum(),
                high_count=(x>=hi).sum(),low_mae=y[x<=lo].mean(),high_mae=y[x>=hi].mean(),
                spearman_to_error=spearmanr(x,y).statistic))
    dump(out/'calibration.csv',rows)
    for row in rows:print(row,flush=True)
def zones(d,j,r):
    m=masks(r,j)
    if j:
        v=np.load(base.parent/'axis5'/d.name/f'seen_{j}.npy')
        m.update(seen=v,not_seen=~v)
    return m
@torch.no_grad()
def run(groups,name):
    torch.set_num_threads(3)
    out=dest/name
    out.mkdir(exist_ok=True)
    if name=='calibration':
        reliability(out)
        return
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    sp=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).cpu().eval()
    rec=[];stats=[];changes=[]
    for r in cases():
        d,src,old,K,T,other=setup(r)
        folder=dest/d.name
        for g in groups:
            source=d if g in ['W','F4Complete','F4Uniform512'] else folder
            if source==folder:
                log=folder/(g+'.json')
                for _ in range(600):
                    if log.exists():break
                    time.sleep(1)
                stat=json.loads(log.read_text())
                assert digest(folder/(g+'.pt'))==stat['weights']
                for e in stat.pop('events'):changes.append(dict(n=r['n'],group=g,**e))
                stats.append(stat)
            for j,view in [(25,'held18'),(24,'end20'),(0,'source')]:
                pred=read(source/f'{g}_{j}.png')
                ref=read(reference(r,j))
                for z in table(folder,g,pred,ref,zones(d,j,r),net,sp):
                    rec.append(dict(n=r['n'],scene=d.name,view=view,**z))
        print('done',r['n'],name)
    dump(out/'scores.csv',rec)
    dump(out/'timing.csv',stats)
    if changes:dump(out/'events.csv',changes)
    means=[]
    for k,rows in cuts(rec,['view','region','group']):
        assert len(rows)==3
        means.append(dict(**k,scenes=3,**{t:round(float(np.mean([z[t] for z in rows])),7) for t in ['psnr','ssim','lpips','f1']}))
    dump(out/'means.csv',means)
    print('scoring finished',name)
if __name__=='__main__':run(sys.argv[2:],sys.argv[1])
