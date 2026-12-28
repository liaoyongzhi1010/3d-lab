"""Standalone scoring on server after rendering."""
from key20_data import *
from region500_metrics import lpips,tensor,read,dump,load,cuts,structural_similarity,avg
from key20_fit import grid
anchors0=['A','B','W','Equal','Mix']
@torch.no_grad()
def score(test,groups,title,extra=False):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval()
    spatial=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).eval()
    records=[]
    for r in rows(test):
        k,b,d,a,gen,held=f.paths(r['n'],test)
        folder=base/k
        gt0=root/'results/single15/review'/k/'GT.png' if test else folder/'GT.png'
        for i in [r['frame']]+([0]+held if extra else []):
            assert i==0 or i not in gen
            outer=i==r['frame']
            gt=read(gt0 if outer else b/'source.png' if i==0 else root/'data/evaluation'/b.parent.name/k/f'{i:02}.png')
            masks={'full':np.ones(gt.shape[:2],bool)}
            if i:
                q=np.load(folder/'mask.npz' if outer else out/k/'masks'/f'{i:02}.npz')
                masks.update({j:q[j] for j in ['unseen','original','visible','edge']})
            for g in groups:
                fn=folder/(g+('.png' if outer else f'_{i}.png'))
                if not outer and g in anchors0:
                    fn={'A':b/'A','B':b/'single'/('B_60' if test else 'B_32')}.get(g,out/k/g)/f'{i:02}.png'
                im=read(fn)
                x,y=tensor(im),tensor(gt)
                mp=spatial(x,y)[0,0].numpy()
                s,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                mse=np.square(im.astype(float)-gt).mean(2)
                for reg,m in masks.items():
                    if not m.any():continue
                    records.append(dict(scene=k,view='outer' if outer else 'inner' if i else 'source',frame=i,region=reg,group=g,pixels=int(m.sum()),
                        psnr=10*np.log10(255**2/mse[m].mean()),ssim=s if reg=='full' else ss[m].mean(),
                        lpips=net(x,y).item() if reg=='full' else float(mp[m].mean())))
        print('scored',k,flush=True)
    scenes=[dict(**keys,views=len(rs),**avg(rs)) for keys,rs in cuts(records,['scene','view','region','group'])]
    macro=[dict(**keys,scenes=len(rs),views=sum(x['views'] for x in rs),**avg(rs)) for keys,rs in cuts(scenes,['view','region','group'])]
    for suffix,arr in [('views',records),('scenes',scenes),('macro',macro)]:dump(base/(title+'_'+suffix+'.csv'),arr)
    for z in macro:
        if z['view']=='outer' and z['region']=='unseen':print(z)
if __name__=='__main__':score(False,anchors0+list(grid),'dev')

