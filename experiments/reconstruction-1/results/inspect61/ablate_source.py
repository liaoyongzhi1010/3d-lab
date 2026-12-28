"""Measurement only. Predict from the source and TGS, then compare against held-out masks."""
from tables import *
import cv2,numpy as np
from PIL import Image
from pipeline import cameras
cv2.setNumThreads(1)
def filters(i,seed):
    d=root/'runs'/f'{i}-{seed}'
    src=root/'data'/i
    m=np.array(Image.open(src/'input.png').convert('RGBA'))[:,:,3]>127
    # Allow two 320px-equivalent pixels at the source silhouette.
    near=cv2.dilate(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0
    K0=cameras(size=640)[1][0]
    e,k=cameras()
    d0=np.load(src/'raw.npz')['depth']
    j,h=[np.load(d/(a+'gate.npz'))['gaps'].astype(bool) for a in ('J-','')]
    out=np.zeros_like(j)
    extra=np.stack([cv2.dilate(a.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0 for a in j])
    votes=np.zeros(j.shape,dtype=int)
    for v in range(6):
        y,x=np.nonzero(j[v])
        if not len(x):continue
        ray=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(k[v]).T
        p=(ray*d0[v,y,x,None]-e[v,:3,3])@e[v,:3,:3]
        q=np.stack([p[:,1],-p[:,2],2.-p[:,0]],1)@K0.T
        u,t=np.floor(q[:,:2]/q[:,2:]).astype(int).T
        inside=(u>=0)&(t>=0)&(u<640)&(t<640)&(q[:,2]>.05)
        out[v,y[inside],x[inside]]=~near[t[inside],u[inside]]
        for w in range(6):
            if w==v:continue
            q=(p@e[w,:3,:3].T+e[w,:3,3])@k[w].T
            u,t=np.floor(q[:,:2]/q[:,2:]).astype(int).T
            valid=(u>=0)&(t>=0)&(u<320)&(t<320)&(q[:,2]>.05)
            votes[v,y[valid],x[valid]]+=extra[w,t[valid],u[valid]]
    return dict(J=j,K=h,source=j&out,K_source=h&out,one=j&(votes>=1),two=j&(votes>=2))
def run():
    results=[]
    for b,i,s in wanted():
        t=root/'truth'/i/'masks.npz'
        if not t.is_file():continue
        tests=filters(i,s)
        truth=np.load(t)['truth']
        for arm,a in tests.items():
            results.append(dict(group=get(root/'data'/i/'source.json')['collection'],id=i,seed=s,arm=arm,n=int(a.sum()),background=int((a&~truth).sum())))
    assert len(results)==180
    put('source_filter.csv',results)
    summaries=[]
    for group in ['GSO','synthetic']:
        for arm in tests:
            subset=[r for r in results if r['arm']==arm and r['group']==group]
            n=sum(r['n'] for r in subset)
            hits=sum(r['background'] for r in subset)
            eligible={r['id'] for r in subset if r['n']}
            macro=mean(sum(r['background'] for r in subset if r['id']==i)/sum(r['n'] for r in subset if r['id']==i) for i in sorted(eligible)) if eligible else None
            if arm=='J':base=hits
            summaries.append(dict(group=group,arm=arm,objects=len(eligible),n=n,background=hits,ratio=hits/n if n else None,retained=hits/base,macro=macro))
    put('source_summary.csv',summaries)
if __name__=='__main__':run()
