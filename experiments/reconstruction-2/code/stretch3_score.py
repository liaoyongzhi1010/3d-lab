"""Offline only. Full LPIPS is scalar. Region scores average the spatial LPIPS map."""
from stretch3_prepare import *
from detail20_score import table
from region500_metrics import read,lpips,dump,cuts
import csv,time
labels=['reliable','risk','unseen']
def reference(r,j):
    k=r['scene']
    a=prev/k
    if j==0:return a/'sweep/source.png'
    row=next(z for z in csv.DictReader((prev/'provenance.csv').open()) if z['scene']==k)
    ref=a/'GT.png' if j==24 else a/'second/GT.png'
    assert digest(ref)==row['gt_sha' if j==24 else 'gt_aux_sha']
    return ref
def pics(r,j,groups):
    d=base/r['scene']
    return {g:(d/'Video.png' if g=='Video' else reference(r,j) if g=='GT' else d/f'{g}_{j}.png') for g in groups}
def masks(r,j):
    d=base/r['scene']
    m={'full':np.ones((320,512),bool)}
    if j:
        reg=np.load(d/f'{j}.npz')['reg']
        m.update({name:reg==k for k,name in enumerate(labels)})
        assert np.all(sum(m[k].astype(int) for k in labels)==1)
        if j==24:
            x,y=regions[r['n']]
            box=np.zeros_like(reg,bool)
            box[y:y+110,x:x+160]=True
            m['box']=box
    return m
@torch.no_grad()
def score(name,groups):
    torch.set_num_threads(3)
    net=lpips.LPIPS(net='alex',version='0.1',verbose=False).cpu().eval()
    spatial=lpips.LPIPS(net='alex',version='0.1',spatial=True,verbose=False).cpu().eval()
    out=base/name
    out.mkdir(exist_ok=True)
    records=[];times=[];areas=[]
    for r in cases():
        d,src,old,K,T,other=setup(r)
        for g in ['ready']+groups:
            for _ in range(1200):
                if (d/(g+'.json')).exists():break
                time.sleep(1)
            info=json.loads((d/(g+'.json')).read_text())
            times.append(dict(n=r['n'],group=g,**{k:info.get(k,'') for k in ['steps','added','seconds','peak_alloc_MiB','peak_reserved_MiB','sha','weights']}))
        for j,ang in [(24,r['angle']),(25,other['angle']),(0,0.)]:
            ref=read(reference(r,j))
            m=masks(r,j)
            if j==24:
                areas.append(dict(n=r['n'],**{reg:int((m[reg]&m['box']).sum()) for reg in labels}))
            for g,path in pics(r,j,['W']+(['Video'] if j==24 else [])+groups).items():
                for z in table(d,g,read(path),ref,m,net,spatial):
                    records.append(dict(n=r['n'],scene=r['scene'],view={0:'source',24:'end20',25:'held18'}[j],angle=ang,**z))
        print('scored',r['n'])
    dump(out/'scores.csv',records)
    dump(out/'timing.csv',times)
    dump(out/'box.csv',areas)
    means=[]
    for key,rs in cuts(records,['view','region','group']):
        assert len(rs)==3
        means.append(dict(**key,scenes=len(rs),**{t:round(float(np.mean([z[t] for z in rs])),6) for t in ['psnr','ssim','lpips','f1']}))
    dump(out/'means.csv',means)
if __name__=='__main__':score(sys.argv[1],sys.argv[2:])

