"""Same camera. Integrate footprints with a 4-point box quadrature, also for both controls."""
from focus4_fit import *
def pixel(model,K,T):
    off=1/np.sqrt(12.)
    vals=[]
    for x,y in [(-off,-off),(off,-off),(-off,off),(off,off)]:
        k=K.copy()
        k[0,2]+=x
        k[1,2]+=y
        vals.append(f.render(model,k,T))
    return torch.stack(vals).mean(0)
@torch.no_grad()
def run(r,g):
    d,src,old,K,T,_=setup(r)
    w=src/'wide.pt' if g=='W' else d/(g+'.pt')
    name='F4AA'+g
    if (d/(name+'.json')).exists():return
    tic=f.start(name,5000)
    pc=torch.load(w,weights_only=True,map_location='cuda')
    for j in [0,24,25]:
        f.save(pixel(pc,K[j],T[j]),d/f'{name}_{j}.png')
    f.report(tic,d/(name+'.json'),scene=r['scene'],group=name,sha=digest(Path(__file__)),weights=digest(w),steps=0)
if __name__=='__main__':
    for r in cases():
        for g in sys.argv[1:]:run(r,g)

