"""Metrics and exact 2 x 3 ControlNet inputs. No view or object selection."""
from depth35_core import *
import cv2
def count(m):
    num,labels,stats,_=cv2.connectedComponentsWithStats((~m).astype('uint8'),connectivity=4)
    return sum(1 for x,y,w,h,n in stats[1:] if x>0 and y>0 and x+w<320 and y+h<320 and n>=40)
def one(c,tags):
    d=where(c);data={}
    with np.load(X/c/'truth.npz') as f:
        m=f['mask'];gt=f['depth'];E,K=cameras()
        assert np.allclose(f['view'],E) and np.allclose(f['K'],K)
    for t in tags:
        if t=='gt':
            v=gt;a=m
        else:
            p=X/c/'si/geometry.npz' if t=='raw' else d/(t+'.npz')
            with np.load(p) as f:v=f['depth'];a=f['mask']
        if t=='raw':
            # SI renders the baseline at radius 1.8. Report this as a scale sanity check only.
            same=X/c/'SI.png'
        elif t=='gt':same=X/c/'GTdepth.png'
        else:same=d/(t+'.png')
        packed=np.array(Image.open(same).convert('RGBA'))
        split=packed.reshape(3,320,2,320,4).transpose(0,2,1,3,4).reshape(6,320,320,4)
        assert np.array_equal(split[:,:,:,3]>127,a) and np.array_equal(np.array(encode(v,a)),packed)
        common=a&m
        assert common.any((1,2)).all()
        shift=float(np.median(v[common]-gt[common]))
        rows=[]
        for i in range(6):
            b=common[i];delta=(v[i]-gt[i])[b]
            rows.append(dict(id=i+1,iou=float(b.sum()/(a[i]|m[i]).sum()),coverage=float(b.sum()/m[i].sum()),
                      precision=float(b.sum()/a[i].sum()),z_abs=float(abs(delta).mean()),z_med=float(abs(delta-shift).mean()),
                      holes=count(a[i]),gt_holes=count(m[i]),hit=float((abs(delta)<.05).sum()/(a[i]|m[i]).sum())))
        data[t]=rows
    (d/'scores.json').write_text(json.dumps(data,indent=2))
    print(c,' '.join('%s %.3f'%(k,np.mean([z['iou'] for z in v])) for k,v in data.items()),flush=True)
if __name__=='__main__':
    for c in CASES:one(c,['raw','si','sida','tgs','tgsda','sharp',*sys.argv[1:],'gt'])
