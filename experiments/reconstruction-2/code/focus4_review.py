"""Evaluate independent camera, removing all added Gaussians as a causal control."""
from stretch3_score import *
from focus4_pcd import keypose
from focus4_side import edgebox
@torch.no_grad()
def evaluate(groups):
    torch.set_num_threads(3)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    sp=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).cpu().eval()
    folder=base/'f4review'
    folder.mkdir(exist_ok=True)
    out=[];effects=[];perf=[]
    for r in cases():
        d,src,old,K,T,other=setup(r)
        s,pose,key,_=keypose(d)
        cam=np.load(s/'poses.npz')
        for g in groups:
            p=d/(g+'.json')
            a=json.loads(p.read_text())
            perf.append(dict(n=r['n'],group=g,**{k:a.get(k,'') for k in ['steps','added','seconds','peak_alloc_MiB','peak_reserved_MiB','sha','weights']}))
        for j,ang in [(24,r['angle']),(25,other['angle']),(0,0.)]:
            if j:assert np.min(np.linalg.norm(cam['T']-T[j],axis=(1,2)))>1e-5
            m=masks(r,j)
            if j:
                x,y,x1,y1=edgebox(r)
                side=np.zeros((320,512),bool);side[y:y1,x:x1]=True
                m['side']=side
            gt=read(reference(r,j))
            for g in ['W']+groups:
                names=[g]
                if (d/f'{g}_omit_{j}.png').exists():names.append(g+'_omit')
                for h in names:
                    im=read(d/f'{h}_{j}.png')
                    for z in table(d,h,im,gt,m,net,sp):
                        out.append(dict(n=r['n'],scene=r['scene'],view={0:'source',24:'end20',25:'held18'}[j],angle=ang,**z))
                if len(names)==2:
                    v=np.load(d/f'{g}_alpha_{j}.npy')
                    for region,mask in m.items():
                        effects.append(dict(n=r['n'],view={0:'source',24:'end20',25:'held18'}[j],region=region,group=g,contribution=v[mask].mean(),fraction_above_half=(v[mask]>.5).mean()))
        print('evaluated',r['n'])
    dump(folder/'scores.csv',out)
    dump(folder/'contribution.csv',effects)
    dump(folder/'timing.csv',perf)
    means=[]
    for k,rows in cuts(out,['view','region','group']):
        assert len(rows)==3
        means.append(dict(**k,scenes=len(rows),**{t:round(float(np.mean([z[t] for z in rows])),6) for t in ['psnr','ssim','lpips','f1']}))
    dump(folder/'means.csv',means)
if __name__=='__main__':evaluate(sys.argv[1:])

