"""Diagnostics against synthetic supervision and input. No GT."""
from stretch3_prepare import *
import csv
def diagnose(name,groups):
    out=base/name
    out.mkdir(exist_ok=True)
    records=[]
    for r in cases():
        d,src,old,K,T,other=setup(r)
        real=f.rgb(src/'wide.png')[:,28:-28]
        m=np.load(d/'24.npz')
        target=m['U'].astype('f')/255
        reg=m['reg']
        x,y=regions[r['n']]
        box=np.zeros_like(reg,bool)
        box[y:y+110,x:x+160]=True
        def gray(a):return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        def gradient(a):
            u=gray(a)
            return np.stack([cv2.Sobel(u,-1,1,0),cv2.Sobel(u,-1,0,1)],-1)/8
        def avg(a):return round(float(a.mean()),6)
        for g in ['W']+groups:
            a=f.rgb(d/f'{g}_24.png')
            z=f.rgb(d/f'{g}_0.png')
            srcerr=avg(np.abs(z-real)*255)
            for t,v in [('box',box),('risk',reg==1),('unseen',reg==2),('reliable',reg==0)]:
                alfile=d/f'{g}_alpha_24.npy'
                add=np.load(alfile) if alfile.exists() else np.zeros_like(reg)
                records.append(dict(n=r['n'],group=g,area=t,
                    video_mae=avg(np.abs(a-target)[v]*255),video_grad_mae=avg(np.abs(gradient(a)-gradient(target))[v]*255),
                    source_mae=srcerr,added_contribution=avg(add[v]),stable=avg(m['stable'][v]/255)))
    with (out/'transfer.csv').open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
if __name__=='__main__':diagnose(sys.argv[1],sys.argv[2:])

