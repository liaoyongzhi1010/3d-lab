"""Additional 18 degree camera challenge in reused scenes. All fitting precedes reference decoding."""
import json,sys,gzip,pickle,hashlib
import numpy as np, torch
import prepare as p
from width_model import rep,out,idx,f,getlock
from prepare import root
from width_masks import project
from region500_metrics import lpips,structural_similarity,tensor,read,dump,cuts,load
from PIL import Image
names=['A','B','W','Equal','NoVideo','NoProbe','OneCrop','Mix']
file=rep/'unseen18.json'
def select():
    assert getlock()['primary']=='Mix'
    known=json.loads((root/'results/single15/review/cameras.json').read_text())
    meta=pickle.load(gzip.open(p.data/'test.pickle.gz'))
    rows=[]
    for n in idx(True):
        k,b,d,a,gen,held=f.paths(n,True)
        r=next(r for r in known if r['scene']==k)
        m=meta[k]
        p.ids=range(len(m['poses']))
        E,T,K=p.camera(m)
        T[:,:3,3]*=a['scale']
        assert np.allclose(a['T'],T[:gen[-1]+1]) and np.allclose(a['K'],K[:gen[-1]+1])
        angle=np.degrees(np.arccos(np.clip((np.trace(T[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
        prior={r['frame']+off for off in (-8,-4,0,2)}
        choices=[i for i in range(gen[-1]+1,len(T)) if i not in prior and abs(angle[i]-18)<=.5]
        row=dict(n=n,scene=k,frame=-1,end=gen[-1],excluded=sorted(prior))
        if choices:
            i=min(choices,key=lambda i:abs(angle[i]-18))
            row.update(frame=i,angle=float(angle[i]),timestamp=int(m['timestamps'][i]),K=K[i].tolist(),T=T[i].tolist())
        rows.append(row)
    file.open('x').write(json.dumps(dict(method=getlock(),groups=names,cameras=rows),indent=2))
    print([(r['n'],r['frame'],r.get('angle')) for r in rows])
def selected():
    data=json.loads(file.read_text())
    assert data['method']==getlock() and names==data['groups']
    return [r for r in data['cameras'] if r['frame']>0]
def path(k):
    return out/k/'hidden18'
@torch.no_grad()
def render():
    f.start('check',7000)
    for r in selected():
        k,b,d,a,gen,held=f.paths(r['n'],True)
        i=r['frame']
        assert i not in r['excluded'] and i>gen[-1]
        folder=path(k)
        folder.mkdir(exist_ok=True)
        loc=out/k
        K,T=np.array(r['K']),np.array(r['T'])
        z=np.load(loc/'wide_depth.npy')
        z[:,28:-28]=np.load(b/'depth_layers.npy')[0]
        _,seen,edge=project(f.rgb(loc/'wide.png'),z,a['K'][0],K,T)
        _,s,e=f.project(f.rgb(b/'source.png'),z[:,28:-28],a['K'][0],K,T)
        np.savez(folder/'mask.npz',original=~s&~e,visible=s&~e,unseen=~s&~e&~seen&~edge,edge=e)
        for g in names:
            fn={'A':b/'layers.pt','B':b/'single/B_60/final.pt','W':loc/'wide.pt'}.get(g,loc/g/'final.pt')
            pc=torch.load(fn,weights_only=True,map_location='cuda')
            f.save(f.render(pc,K,T),folder/(g+'.png'))
        print(k,flush=True)
def reference():
    import final_tracks as ft
    for r in selected():
        for g in names:assert (path(r['scene'])/(g+'.png')).is_file()
    ft.f.active=lambda:[r['n'] for r in selected()]
    for n,k,j,e in ft.f.entries():
        r=next(t for t in selected() if t['scene']==k)
        i=r['frame']
        assert i>j and int(e['timestamps'][i])==r['timestamp']
        assert np.allclose(e['cameras'][i,:4].numpy(),(np.linalg.inv(p.A)@np.array(r['K']))[[0,1,0,1],[0,1,2,2]]/np.array(p.cfg['input_wh']*2),atol=1e-5)
        p.frame(e,i).save(path(k)/'GT.png')
@torch.no_grad()
def score():
    torch.set_num_threads(3)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval()
    spatial=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).eval()
    rows=[]
    for r in selected():
        k=r['scene']
        folder=path(k)
        gt=read(folder/'GT.png')
        masks=dict(np.load(folder/'mask.npz'))
        masks['full']=np.ones(gt.shape[:2],bool)
        for g in names:
            im=read(folder/(g+'.png'))
            x,y=tensor(im),tensor(gt)
            mp=spatial(x,y)[0,0].numpy()
            s,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
            for name,m in masks.items():
                assert m.any()
                rows.append(dict(scene=k,view='blind18',frame=r['frame'],region=name,group=g,pixels=int(m.sum()),
                        psnr=10*np.log10(255**2/np.square(im[m].astype(float)-gt[m]).mean()),ssim=s if name=='full' else ss[m].mean(),
                        lpips=net(x,y).item() if name=='full' else float(mp[m].mean())))
    dump(rep/'blind18_views.csv',rows)
    sums=[dict(**key,scenes=len(rs),views=len(rs),**{m:round(np.mean([z[m] for z in rs]),7) for m in ['psnr','ssim','lpips']}) for key,rs in cuts(rows,['view','region','group'])]
    dump(rep/'blind18_macro.csv',sums)
    for z in sums:
        if z['region']=='unseen':print(z)
if __name__=='__main__':{'select':select,'render':render,'ref':reference,'score':score}[sys.argv[1]]()
