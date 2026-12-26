"""Quality diagnostics on identical, paired regions. Evaluation only."""
from mv41_base import *
from real37_eval import mask,cv2
import torch,lpips
def evaluate(L,d,keys):
    source=Path(os.environ["PREV"])/d.name
    if d.name.startswith("T10"):source=Path(os.environ["OLD"])/"seat"/d.name
    t=grid(source/'GT.png')
    g=grid(source/'gt-mask.png')[...,0]>0
    gt=to_tensor(t)
    for k in keys:
        loc=source if k in 'ABNC' and not d.name.startswith('T10') else d
        p=loc/(k+'.png')
        if not p.is_file() or not (loc/('measure_'+k+'.json')).is_file():continue
        x=grid(p)
        assert read(loc/(k+'.json'))['rgb']==sha(p)
        # Always compare a prediction and the GT with the same background, using
        # the union to retain extra object parts and a four-pixel edge allowance.
        hand=np.stack([mask(v) for v in x])
        union=np.stack([cv2.dilate(q.astype('uint8'),np.ones((9,9),'uint8'))>0 for q in g|hand])
        xx=np.where(union[...,None],x,t)
        # A second comparison uses the fixed GT bounding box, enlarged by 20%.
        boxes=[]
        for v in range(6):
            y,u=np.where(g[v])
            b=max(y.max()-y.min(),u.max()-u.min())
            s=min(320,int(b*1.20+2))
            l,r=[int(np.clip((z.min()+z.max()-s)//2,0,320-s)) for z in (y,u)]
            boxes.append([l,r,s])
        def crop(z):
            return to_tensor(np.stack([cv2.resize(pic[r:r+s,c:c+s],(256,256),interpolation=cv2.INTER_LINEAR) for pic,(r,c,s) in zip(z,boxes)]))
        def dist(a,b):return L(a,b).flatten().tolist()
        a=dist(to_tensor(x),gt);b=dist(to_tensor(xx),gt);c=dist(crop(x),crop(t))
        old=read(loc/('measure_'+k+'.json'))['means']['lpips']
        assert abs(np.mean(a)-old)<.00001
        v=dict(arm=k,case=d.name,rgb=sha(p),gt=sha(source/'GT.png'),full=a,union=b,crop=c,bbox=boxes)
        dump(d/('quality_'+k+'.json'),v)
        print(d.name,k,*[round(np.mean(j),5) for j in (a,b,c)],flush=True)
def to_tensor(x):return torch.from_numpy(x.copy()).permute(0,3,1,2).cuda().float()/127.5-1
if __name__=='__main__':
    with torch.no_grad():
        L=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval().cuda()
        for i in sys.argv[2:]:evaluate(L,D/i,sys.argv[1])
