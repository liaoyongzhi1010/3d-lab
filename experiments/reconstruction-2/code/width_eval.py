"""Server-only evaluation. Checkpoints and masks cannot be modified by this script."""
import sys,time,json,hashlib,csv
from pathlib import Path
import numpy as np, torch, cv2
from width_source import padded
from width_fit import rep,out,root,idx,f,camera,tags,sha
from region500_metrics import tensor, read, dump, cuts, load, lpips, structural_similarity
from PIL import Image, ImageDraw, ImageFont
from single_album import region
# single_album imports final_tracks. Reset the facade path globals for dev subprocess.
import facade_data as fd
def reset_dev():
    fd.tracks=f.dev_tracks
    fd.name='facade15'
    fd.out=root/'results'/fd.name
def path(b,loc,g,i,test):
    name=f'{i:02}.png'
    if g=='A':return root/'results/single15/review'/b.name/'A.png' if i>np.load(b/'poses.npz')['trajectory'][-1] else b/'A'/name
    if g=='B':
        if i>np.load(b/'poses.npz')['trajectory'][-1]:return root/'results/single15/review'/b.name/'B_60.png'
        return b/'single'/('B_60' if test else 'B_32')/name
    return loc/g/name
@torch.no_grad()
def score(test,groups,title):
    if not test:reset_dev()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval()
    spatial=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).eval()
    raw=[]
    cost=[]
    for n in idx(test):
        k,b,d,a,gen,held=f.paths(n,test)
        loc=out/k
        old=root/'data/evaluation'/b.parent.name/k
        Q=camera(k,test)
        rng=np.random.default_rng(123)
        seq=np.concatenate([rng.permutation(gen[1:]) for _ in range(5)]).tolist()
        for g in groups:
            if g in ('A','B','W'):continue
            p=loc/g/'stats.json'
            for t in range(360):
                if p.is_file():break
                time.sleep(2)
            st=json.loads(p.read_text())
            if g.startswith('Side'):
                import width_strip
                assert st['steps']==0 and st['sha']==width_strip.sha and st['added']==17920
                cost.append(st)
                continue
            assert st['steps']==120 and st['sha']==sha and st['count']==(491520 if padded else 442368)
            assert [int(r['frame']) for r in load(p.parent/'trace.csv')]==seq
            cost.append(st)
        for i in [0]+held+[s[0] for s in Q]:
            v='source' if i==0 else 'inner' if i in held else 'outer'
            assert i==0 or i not in gen
            gt=read(b/'source.png' if i==0 else old/f'{i:02}.png' if v=='inner' else root/'results/single15/review'/k/'GT.png')
            masks={'full':np.ones((320,512),bool)}
            if i:
                with np.load(loc/'masks'/f'{i:02}.npz') as z:
                    masks.update({j:z[j] for j in z.files})
            for g in groups:
                im=read(path(b,loc,g,i,test))
                x,y=tensor(im),tensor(gt)
                dist=net(x,y).item()
                mp=spatial(x,y)[0,0].numpy() if i else None
                s,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                err=np.square(im.astype(float)-gt).mean(2)
                for name,m in masks.items():
                    if not m.any():continue
                    raw.append(dict(scene=k,view=v,frame=i,region=name,group=g,pixels=int(m.sum()),
                      psnr=float(10*np.log10(255**2/err[m].mean())),ssim=float(s if name=='full' else ss[m].mean()),lpips=float(dist if name=='full' else mp[m].mean())))
        print('scored',k,flush=True)
        dump(rep/(title+'_partial.csv'),raw)
    dump(rep/(title+'_cost.csv'),cost)
    def avg(rs):return {m:round(np.mean([r[m] for r in rs]),7) for m in ['psnr','ssim','lpips']}
    scenes=[dict(**key,views=len(rs),**avg(rs)) for key,rs in cuts(raw,['scene','view','region','group'])]
    macro=[dict(**key,scenes=len(rs),views=sum(r['views'] for r in rs),**avg(rs)) for key,rs in cuts(scenes,['view','region','group'])]
    for suffix,data in [('views',raw),('scenes',scenes),('macro',macro)]:dump(rep/(title+'_'+suffix+'.csv'),data)
    for r in macro:
        if r['region']=='unseen':print(r)
def lock():
    values={r['group']:r for r in load(rep/'dev_macro.csv') if r['region']=='unseen'}
    def regret(g):
        return sum(max(0,max(float(values[b][m])*s for b in ['W','Equal'])-float(values[g][m])*s)
                   for m,s in [('psnr',1),('ssim',50),('lpips',-1/.03)])
    losses={g:regret(g) for g in ['Cal','Guard']}
    g=min(losses,key=losses.get)
    config=dict(sha=sha,groups=tags,method=g,losses=losses,primary_region='unseen',indices=idx(True))
    (rep/'lock.json').open('x').write(json.dumps(config,indent=2))
    print(config)
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:
        test=sys.argv[1]=='test'
        if test and not padded:raise SystemExit('Retired narrow-padding diagnostic after development.')
        score(test,['A','B','W']+tags,sys.argv[1])
