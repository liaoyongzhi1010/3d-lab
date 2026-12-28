"""Post-fit diagnostics only. Tolerance curves for recovering missing edges and inheriting unmatched ones."""
from detail20_lift import *
from key20_trust import maps
from key20_summary import contour,dist
from region500_metrics import read,dump,cuts
def main(dev):
    data=[]
    for r in (devrows() if dev else rows()):
        folder,loc,b=files(r,dev)
        info=maps(folder)
        gt=read(folder/'GT.png')
        mask=np.load(folder/'mask.npz')['unseen']&info['valid']
        e={g:contour(read(b/(g+'.png'))) for g in ['W','Uniform','Equal144','Joint','Clean','Ray','NoInsert']}
        e['GT']=contour(gt)
        e['Video']=contour(np.uint8(np.rint(info['video']*255)))
        d={g:dist(val) for g,val in e.items()}
        for tol in [1,2,4]:
            missing=mask&e['GT']&(d['W']>tol)
            avail=missing&(d['Video']<=tol)
            other=missing&~avail
            fake=mask&e['Video']&(d['GT']>tol)&(d['W']>tol)
            for g in ['Uniform','Equal144','Joint','Clean','Ray','NoInsert']:
                hit=d[g]<=tol
                a,b1,c=int(missing.sum()),int(avail.sum()),int(fake.sum())
                def rate(region):
                    return float(hit[region].mean()) if region.any() else None
                data.append(dict(n=r['n'],scene=r['scene'],tol=tol,group=g,missing=a,matched=b1,unmatched=c,availability=b1/a if a else None,
                    recovery=rate(avail),recovery_other=rate(other),unmatched_transfer=rate(fake),recovery_all=rate(missing)))
    name='edge_pilot' if dev else 'edge_main'
    dump(base/(name+'_scenes.csv'),data)
    out=[]
    for key,rs in cuts(data,['tol','group']):
        result=dict(**key)
        for m in ['availability','recovery','recovery_other','unmatched_transfer','recovery_all']:
            v=[r[m] for r in rs if r[m] is not None]
            result[m]=float(np.mean(v)) if v else None
            result[m+'_n']=len(v)
        out.append(result)
    dump(base/(name+'_macro.csv'),out)
    for z in out:
        if z['tol']==2:print(z)
if __name__=='__main__':main(sys.argv[1]=='pilot')
