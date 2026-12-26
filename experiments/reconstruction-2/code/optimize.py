"""Only the map key differs across groups. The real RGB at t=0 is never replaced."""
from scene import *
import torch.nn.functional as F
import csv
settings=json.loads((Path(__file__).resolve().parents[1]/"configs/opt.json").read_text())

def residual(a,b):
    u=torch.arange(-5,6,device=a.device,dtype=a.dtype)
    g=torch.softmax(-.5*(u/1.5)**2,dim=0)
    stack=torch.cat([a,b,a.square(),b.square(),a*b],0)
    blur=F.conv2d(F.pad(stack[None],(5,)*4,mode="reflect"),
                  torch.outer(g,g).expand(15,1,11,11).contiguous(),groups=15)[0]
    x,y,xx,yy,xy=blur.chunk(5,dim=0)
    ssim=((2*x*y+.01**2)*(2*(xy-x*y)+.03**2))/((x*x+y*y+.01**2)*(xx-x*x+yy-y*y+.03**2))
    alpha=settings["ssim"]
    return ((1-alpha)*(a-b).abs()+alpha*(1-ssim)).mean(0)

def decode(p):
    return dict(p,scaling=p["scaling"].exp(),opacity=p["opacity"].sigmoid(),rotation=F.normalize(p["rotation"],dim=1))

def run(k,group,*,local_only=False,extra_views=(),minimum_free=11500):
    src,d=paths(k)
    assert (d/"video/complete.json").exists() and (d/"gates/timing.json").exists()
    folder=d/group
    folder.mkdir(exist_ok=True)
    if (folder/"stats.json").exists():return
    t=start(group,minimum_free)
    a=np.load(d/"poses.npz")
    K,T=a["K"],a["T"]
    p=torch.load(d/"layers.pt",map_location="cuda",weights_only=True)
    p["opacity"]=torch.logit(p["opacity"],eps=1e-6)
    p["scaling"]=p["scaling"].clamp_min(1e-8).log()
    opt=torch.optim.Adam([dict(params=[v.requires_grad_(True)],lr=settings["lr"][name]) for name,v in p.items()],eps=1e-8)
    source=image(src/"source.png")
    rng=np.random.default_rng(cfg["seed"])
    schedule=np.concatenate([rng.permutation(gen[1:]) for _ in range(settings["epochs"])])
    losses=[]
    for step,i in enumerate(schedule):
        with np.load(d/"gates"/f"{i:02}.npz") as maps:
            w=torch.from_numpy(maps[group]).cuda()
        if w.sum().item()<=0:continue
        target=image(d/"video"/f"{i:02}.png")
        opt.zero_grad(set_to_none=True)
        pc=decode(p)
        l0=residual(render(pc,K[0],T[0]),source).mean()
        pred=render(pc,K[i],T[i])
        if local_only:
            # Keep SSIM windows from injecting video colors or gradients outside the mask.
            inside=(w>0)[None]
            target=torch.where(inside,target,pred.detach())
            pred=torch.where(inside,pred,pred.detach())
        lv=(w*residual(pred,target)).sum()/w.sum()
        loss=l0+settings["lambda"]*lv
        if not torch.isfinite(loss):raise FloatingPointError((group,step))
        loss.backward()
        opt.step()
        losses.append([step,i,l0.item(),lv.item()])
    assert losses
    with (folder/"trace.csv").open("w") as f:
        writer=csv.writer(f);writer.writerow(["step","frame","source","generated"]);writer.writerows(losses)
    with torch.no_grad():
        pc=decode(p)
        for i in [0]+held+list(extra_views):save(render(pc,K[i],T[i]),folder/f"{i:02}.png")
        torch.save({n:x.cpu() for n,x in pc.items()},folder/"final.pt")
    report(t,folder/"stats.json",scene=k,group=group,updates=len(losses),gaussians=len(p["xyz"]),settings=settings)

if __name__=="__main__":
    for group in settings["groups"]:run(sys.argv[1],group)
