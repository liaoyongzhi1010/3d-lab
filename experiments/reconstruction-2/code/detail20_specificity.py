"""Offline diagnostic. Does the prior place extra contours at useful positions? No changes to the fits."""
from detail20_lift import devrows,rows,files,base,np,sys
from key20_trust import maps
from key20_summary import contour,dist
from region500_metrics import read,dump,cuts

def audit(pilot):
    output=[]
    for r in devrows() if pilot else rows():
        folder,_,b=files(r,pilot)
        values=maps(folder)
        images={k:read(b/(k+'.png')) for k in ['W','Uniform','Equal144','Joint']}
        images['GT']=read(folder/'GT.png')
        images['Video']=np.uint8(np.rint(values['video']*255))
        edges={k:contour(val) for k,val in images.items()}
        d={k:dist(e) for k,e in edges.items()}
        region=np.load(folder/'mask.npz')['unseen'] & values['valid'] & (d['W']>2)
        missing=region & edges['GT']
        for method in ['Video','Uniform','Equal144','Joint']:
            binary=d[method]<=2
            candidates=region & edges[method]
            yes=(d['GT'][candidates]<=2)
            if not (missing.any() and yes.size>=4):continue
            matches=binary[missing].mean()
            coverage=binary[region].mean()
            t=values['temporal'][candidates]
            ix=t.argsort(kind='stable')
            q=len(ix)//4
            output.append(dict(n=r['n'],scene=r['scene'],group=method,n_region=region.sum(),n_missing=missing.sum(),
                n_edges=yes.size,matched=matches,area=coverage,excess=matches-coverage,
                precision=yes.mean(),least_stable=yes[ix[:q]].mean(),most_stable=yes[ix[-q:]].mean()))
    prefix='specificity_'+('pilot' if pilot else 'main')
    dump(base/(prefix+'_scenes.csv'),output)
    summary=[dict(**key,n=len(g),**{m:np.mean([v[m] for v in g]) for m in ('matched','area','excess','precision','least_stable','most_stable')}) for key,g in cuts(output,['group'])]
    dump(base/(prefix+'_macro.csv'),summary)
    print(summary)
if __name__=='__main__':audit(sys.argv[1]=='pilot')
