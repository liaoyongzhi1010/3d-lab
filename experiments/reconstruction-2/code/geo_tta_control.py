"""Matched updates, same source loss, no video target. Offline diagnostics."""
from geo_tta import *
def control(c):
    k,b,v,d=paths(c)
    configure(c)
    from optimize import start,settings,torch,decode,residual,image,render,save,report
    folder=d/"source_only"
    if (folder/"stats.json").exists():return
    folder.mkdir(exist_ok=True)
    conf=json.loads((d/"geo/stats.json").read_text())
    assert settings==conf["settings"]
    t=start("source_only",48000)
    a=np.load(d/"poses.npz")
    K,T=a["K"],a["T"]
    pc=torch.load(d/"layers.pt",map_location="cuda",weights_only=True)
    pc["opacity"]=torch.logit(pc["opacity"],eps=1e-6)
    pc["scaling"]=pc["scaling"].clamp_min(1e-8).log()
    opt=torch.optim.Adam([dict(params=[v.requires_grad_(True)],lr=settings["lr"][name]) for name,v in pc.items()],eps=1e-8)
    src=image(d/"source.png")
    losses=[]
    for n in range(conf["updates"]):
        opt.zero_grad(set_to_none=True)
        loss=residual(render(decode(pc),K[0],T[0]),src).mean()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        final=decode(pc)
        for i in [0]+p.held+[p.gen[-1]]:save(render(final,K[i],T[i]),folder/f"{i:02}.png")
        torch.save({n:x.cpu() for n,x in final.items()},folder/"final.pt")
    report(t,folder/"stats.json",case=c,updates=len(losses),initial=losses[0],last=losses[-1])
if __name__=="__main__":control(sys.argv[1])
