"""Scene-paired inference, Canny edge precision/recall and leave-one-out sensitivity."""
from key20_data import *
from region500_metrics import load,dump,cuts
def contour(im):
    return cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(5,5),1),50,100,L2gradient=True)>0
def dist(a):
    return cv2.distanceTransform((~a).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
def stats(ref,img,mask):
    # Matching allowed throughout the image, counting restricted to the common interior.
    ta=contour(ref)
    ea=contour(img)
    t,e=ta&mask,ea&mask
    tp=int((e&(dist(ta)<=2.)).sum())
    rp=int((t&(dist(ea)<=2.)).sum())
    pred,actual=int(e.sum()),int(t.sum())
    p=tp/max(1,pred)
    r=rp/max(1,actual)
    return dict(found=tp,unsupported=pred-tp,total_gt=actual,precision=p,recall=r,f1=2*p*r/max(1.e-8,p+r))
def summary(title,method,refs):
    data=load(base/(title+'_scenes.csv'))
    rng=np.random.default_rng(123)
    paired=[];loo=[];wins=[];edges=[]
    for key,rs in cuts(data,['view','region']):
        ids=sorted(set(z['scene'] for z in rs))
        if len(ids)<2:continue
        values={(z['scene'],z['group']):z for z in rs}
        boot=rng.integers(len(ids),size=(10000,len(ids)))
        scores=np.zeros((len(ids),3),int)
        for ref in refs:
            for j,met in enumerate(['psnr','ssim','lpips']):
                diff=np.array([float(values[k,method][met])-float(values[k,ref][met]) for k in ids])
                L,H=np.quantile(diff[boot].mean(1),[.025,.975])
                signed=diff*(-1 if j==2 else 1)
                scores[:,j]+=(signed>0)
                paired.append(dict(**key,method=method,baseline=ref,metric=met,n=len(ids),delta=diff.mean(),low=L,high=H,wins=int((signed>0).sum())))
                for i,k in enumerate(ids):
                    loo.append(dict(**key,method=method,baseline=ref,metric=met,omit=k,delta=np.delete(diff,i).mean()))
        for i,k in enumerate(ids):
            wins.append(dict(**key,scene=k,method=method,psnr=scores[i,0],ssim=scores[i,1],lpips=scores[i,2],all_better=int(np.all(scores[i]==len(refs)))))
    from region500_metrics import read
    for z in data:
        if z['view']!='outer' or z['region']!='unseen':continue
        k,g=z['scene'],z['group']
        folder=base/k
        ref=root/'results/single15/review'/k/'GT.png' if title=='review' else folder/'GT.png'
        im=folder/(g+'.png')
        masks=np.load(folder/'mask.npz')
        for reg in ['visible','original','unseen']:
            edges.append(dict(scene=k,group=g,region=reg,**stats(read(ref),read(im),masks[reg])))
    em=[dict(**key,**{m:np.mean([e[m] for e in vals]) for m in ['found','unsupported','total_gt','precision','recall','f1']}) for key,vals in cuts(edges,['region','group'])]
    for suffix,r in [('paired',paired),('sensitivity',loo),('wins',wins),('edges',edges),('edge_macro',em)]:dump(base/(title+'_'+suffix+'.csv'),r)
if __name__=='__main__':summary(sys.argv[1],sys.argv[2],['W','Uniform'])

