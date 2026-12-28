"""Test whether confidence predicts errors. Only audit() may read a camera-matched reference."""
from key20_data import *
from gate import temporal,grid,error
from PIL import Image
from scipy.stats import spearmanr
from region500_metrics import dump,cuts
def maps(folder):
    s=folder/'sweep'
    assert (s/'video/complete.json').exists()
    frame=lambda i:f.rgb(s/'video'/f'{i:02}.png')
    a,b=frame(24),frame(23)
    gray=lambda x:cv2.cvtColor(np.rint(x*255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    flow=cv2.calcOpticalFlowFarneback(gray(a),gray(b),None,.5,4,15,4,5,1.2,0)
    stable=temporal(a[:,:,::-1],b[:,:,::-1])
    # Rectilinear half-time motion approximates the trajectory midpoint, audit only.
    mid=grid-.5*flow
    remap=lambda q:cv2.remap(q,mid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    mask=np.load(s/'24.npz')
    ref=f.rgb(s/'A/24.png')
    seen=mask['visible']&(ref.max(2)>.01)
    bias=np.median((a-ref)[seen],axis=0).clip(-.15,.15)
    U=(a-bias).clip(0,1)
    src=f.rgb(folder/'W.png')
    # W is a 20 degree rendering for diagnostic use only.
    candidate=remap(U)
    delta=cv2.GaussianBlur(np.abs(src-candidate).mean(2),(0,0),5.)
    t=remap(stable)
    approx=(mid[...,0]>=0)&(mid[...,0]<511)&(mid[...,1]>=0)&(mid[...,1]<319)
    c=1/(1+(delta/.15)**2)
    q=t*c
    return dict(video=candidate,temporal=t,agreement=c,joint=q,valid=approx)
def audit(test):
    from region500_metrics import load
    report=[]
    for r in rows(test):
        k=r['scene']
        folder=base/k
        m=maps(folder)
        np.savez_compressed(folder/'diagnostic.npz',**m)
        gt=f.rgb(root/'results/single15/review'/k/'GT.png' if test else folder/'GT.png')
        va=np.abs(gt-m['video']).mean(2)
        wa=np.abs(gt-f.rgb(folder/'W.png')).mean(2)
        masks=np.load(folder/'mask.npz')
        for reg in ['visible','unseen']:
            ok=masks[reg]&m['valid']
            for name in ['temporal','agreement','joint']:
                s=m[name][ok]
                a,b=va[ok],wa[ok]
                ix=np.argsort(s,kind='stable')
                p=len(ix)//4
                rho=float(spearmanr(s,-a).statistic)
                for quart in range(4):
                    sel=ix[quart*p:(quart+1)*p if quart<3 else len(ix)]
                    report.append(dict(scene=k,region=reg,map=name,quartile=quart+1,n=len(sel),confidence=float(s[sel].mean()),
                        video_mae=float(a[sel].mean()),W_mae=float(b[sel].mean()),video_better=float((a[sel]<b[sel]).mean()),gain=float((b[sel]-a[sel]).mean()),rho=rho))
    means=[dict(**key,**{j:np.mean([r[j] for r in rr]) for j in ('confidence','video_mae','W_mae','video_better','gain','rho')}) for key,rr in cuts(report,['region','map','quartile'])]
    for suf,data in [('scenes',report),('macro',means)]:dump(base/(('test' if test else 'dev')+'_trust_'+suf+'.csv'),data)
if __name__=='__main__':audit(sys.argv[1]=='test')

