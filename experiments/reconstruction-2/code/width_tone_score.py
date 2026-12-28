"""Offline paired scoring for source color prior, disjoint from training."""
import sys,json,torch,cv2,numpy as np
from width_tone import variants,rep,out,root,idx,f,camera,sha,config
from region500_metrics import lpips,tensor,read,dump,load,cuts,structural_similarity
def select():
    data={e['group']:e for name in ['dev','tone_dev'] for e in load(rep/(name+'_macro.csv')) if e['region']=='unseen'}
    def loss(g):
        return sum(max(0,max(float(data[b][m])*s for b in ['W','Equal'])-float(data[g][m])*s)
                   for m,s in [('psnr',1),('ssim',50),('lpips',-1/.03)])
    l={k:loss(k) for k in variants(False)}
    key=min(l,key=l.get)
    q=dict(sha=sha,beta=variants(False)[key][1],primary=variants(False)[key][0],scores=l)
    (rep/'tone_lock.json').open('x').write(json.dumps(q,indent=2))
    print(q)
@torch.no_grad()
def score(test):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':f.start('score',5100)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).to(device).eval()
    spatial=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).to(device).eval()
    rows=[];costs=[]
    for n in idx(test):
        k,b,d,a,gen,held=f.paths(n,test)
        loc=out/k
        tests=[(i,'source' if not i else 'inner') for i in [0]+held]+[(i,'outer') for i,_,_ in camera(k,test)]
        if test:tests+=[(r['frame'],'blind18') for r in json.loads((rep/'unseen18.json').read_text())['cameras'] if r['scene']==k and r['frame']>0]
        for i,v in tests:
            assert i==0 or i not in gen
            name='extra.png' if v=='blind18' else f'{i:02}.png'
            gt=read(b/'source.png' if not i else root/'data/evaluation'/b.parent.name/k/name if v=='inner' else loc/'hidden18/GT.png' if v=='blind18' else root/'results/single15/review'/k/'GT.png')
            masks={'full':np.ones(gt.shape[:2],bool)}
            if i:masks.update(dict(np.load(loc/'hidden18/mask.npz' if v=='blind18' else loc/'masks'/f'{i:02}.npz')))
            for g in variants(test):
                dest=loc/'tone'/g
                if i==0:
                    cost=json.loads((dest/'stats.json').read_text())
                    assert cost['sha']==sha
                    costs.append(cost)
                im=read(dest/name)
                x,y=tensor(im).to(device),tensor(gt).to(device)
                mp=spatial(x,y)[0,0].cpu().numpy()
                s,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                mse=np.square(im.astype(float)-gt).mean(2)
                for reg,m in masks.items():
                    if not m.any():continue
                    rows.append(dict(scene=k,view=v,frame=i,region=reg,group=g,pixels=int(m.sum()),
                        psnr=10*np.log10(255**2/mse[m].mean()),ssim=s if reg=='full' else ss[m].mean(),
                        lpips=net(x,y).item() if reg=='full' else float(mp[m].mean())))
        print('scored',k,flush=True)
    def avg(rs):return {m:round(np.mean([x[m] for x in rs]),7) for m in ['psnr','ssim','lpips']}
    scenes=[dict(**keys,views=len(rs),**avg(rs)) for keys,rs in cuts(rows,['scene','view','region','group'])]
    macro=[dict(**keys,scenes=len(rs),views=sum(x['views'] for x in rs),**avg(rs)) for keys,rs in cuts(scenes,['view','region','group'])]
    for suffix,arr in [('views',rows),('scenes',scenes),('macro',macro),('cost',costs)]:
        dump(rep/('tone_'+sys.argv[1]+'_'+suffix+'.csv'),arr)
    for z in macro:
        if z['region']=='unseen':print(z)
if __name__=='__main__':
    if sys.argv[1]=='select':select()
    else:score(sys.argv[1]=='test')
