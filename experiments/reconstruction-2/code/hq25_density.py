"""Exploratory stratification using the pre-existing 0.6 point-density threshold, no re-fitting."""
from hq25_score import base,prev,rows,dir,dump,cuts,getimages,np
from detail20_anchor import density
from detail20_run import paths
from key20_summary import stats,contour,dist

def groups(r):
    k=r['scene']
    m=np.load(prev/k/'mask.npz')
    loc=prev/'init'/k
    z=np.load(loc/'wide_depth.npy')
    z[:,28:-28]=np.load(paths(r['n'],False)[1]/'depth_layers.npy')[0]
    a=np.load(base/k/'poses.npz')
    rho=density(a['center'][-1],a['T'][-1],a['center'][0],z)
    return dict(low=m['visible']&(rho<.6),regular=m['visible']&(rho>=.6),boundary=m['edge'],unseen=m['unseen'])

def main():
    data=[]
    for r in rows:
        sets=groups(r)
        imgs=getimages(r)
        gt=imgs['GT']
        real=contour(gt)
        missing=real&(dist(contour(imgs['W']))>2.)
        for region,sel in sets.items():
            if not sel.any():continue
            for g in ['W','render','raw','color','gated']:
                im=imgs[g]
                edge=contour(im)
                d=dist(edge)
                den=(sel&missing).sum()
                data.append(dict(n=r['n'],scene=r['scene'],region=region,group=g,pixels=sel.sum(),
                    mae=(np.abs(im.astype(float)-gt)[sel].mean()/255),f1=stats(gt,im,sel)['f1'],
                    missed=den,recovered=(d[sel&missing]<=2).mean() if den else None,
                    unsupported_10k=10000*(edge&sel&(dist(real)>2)).sum()/sel.sum()))
    dump(dir/'density.csv',data)
    out=[]
    for key,v in cuts(data,['region','group']):
        good=[q['recovered'] for q in v if q['recovered'] is not None]
        out.append(dict(**key,n=len(v),n_edge=len(good),recovered=np.mean(good) if good else None,
            **{m:np.mean([r[m] for r in v]) for m in ['pixels','mae','f1','unsupported_10k']}))
    dump(dir/'density_macro.csv',out)
if __name__=='__main__':main()
