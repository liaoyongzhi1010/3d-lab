"""Exploratory distance-to-support analysis, endpoint only. All distances in 512x320 pixels."""
from hq25_score import rows,base,prev,dir,getimages,dump,np,dist,contour,cuts,json
import cv2
def run():
    data=[]
    for r in rows:
        k=r['scene']
        imgs=getimages(r)
        a=np.load(prev/k/'mask.npz')
        b=np.load(base/k/'post/gate.npz')
        unobserved=a['unseen']
        distance=dist(b['seen']&~b['edge'])
        target=contour(imgs['GT'])
        missing=target&(dist(contour(imgs['W']))>2)
        for region,mask in [('near',unobserved&(distance<=32)),('far',unobserved&(distance>32))]:
            if not mask.any():continue
            for g in ['W','render','raw','gated']:
                edge=contour(imgs[g])
                found=int((missing&mask&(dist(edge)<=2)).sum())
                count=int((mask&missing).sum())
                wrong=int((edge&mask&(dist(target)>2)).sum())
                data.append(dict(n=r['n'],scene=k,region=region,group=g,pixels=int(mask.sum()),missing=count,found=found,
                    hit=found/count if count else None,unmatched_10k=10000*wrong/mask.sum(),
                    mae=float(np.abs(imgs[g].astype(float)-imgs['GT'])[mask].mean()/255)))
    dump(dir/'distance.csv',data)
    report=[]
    for key,rs in cuts(data,['region','group']):
        eligible=[s['hit'] for s in rs if s['hit'] is not None]
        report.append(dict(**key,n=len(rs),n_edge=len(eligible),hit=np.mean(eligible) if eligible else None,
            mae=np.mean([s['mae'] for s in rs]),unmatched_10k=np.mean([s['unmatched_10k'] for s in rs])))
    dump(dir/'distance_macro.csv',report)
if __name__=='__main__':run()
