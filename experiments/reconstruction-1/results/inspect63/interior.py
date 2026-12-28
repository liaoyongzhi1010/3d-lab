"""Exclude the boundary on both the TGS and preview sides. Produce six-view check masks."""
from audit import *
from local import cv2, disk
from PIL import Image
def runall():
    out=[]
    for i,s,group,p,d,k,m,gt in jobs():
        depth=np.load(d)[k]
        fg=image(m,'RGBA')[...,3]>127
        preview=image(p)
        inside=np.stack([cv2.erode(z.astype('uint8'),disk(4))>0 for z in fg])
        for mode in ['camera','box']:
            res=test(preview,depth,fg,mode=='box')
            t=None if not gt.is_file() else np.load(gt)['truth'].astype(bool) if gt.suffix=='.npz' else image(gt)[...,0]>0
            for role,x in res.items():
                for region,b in [('inside',inside),('edge',~inside)]:
                    y=b&x
                    out.append(dict(id=i,seed=s,group=group,mode=mode,role=role,region=region,n=int(y.sum()),true_object=int((y&t).sum()) if t is not None else None))
            if mode!='camera':continue
            y=res['support']&inside
            a=np.zeros(y.shape,'uint8')
            a[res['dispute']]=1
            a[y]=2
            h=Path('audit_masks');h.mkdir(exist_ok=True)
            Image.fromarray(a.reshape(3,2,320,320).transpose(0,2,1,3).reshape(960,640)).save(h/((('supp-' if i in ['G06','G08'] else '')+i)+'-'+s+'.png'))
        print(i,s)
    with open('interior.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print('INTERIOR_READY')
if __name__=='__main__':runall()
