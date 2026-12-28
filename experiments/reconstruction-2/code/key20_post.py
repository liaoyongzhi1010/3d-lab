"""Post-hoc crossover of baseline fit and frozen residual. No new b or eta selection."""
from key20_color import *
import key20_final as fx
import key20_ref as cf
import key20_score as sc
from key20_summary import stats
from region500_metrics import read,dump,cuts,avg
from key20_fit import make
from key20_size import maps
from key20_fresh import sel
from key20_data import root
extra=['EqualPlus','EqualLocal','EqualBase','PlainPlus']
spec=fx.methods()['Ours']
sha_post=hashlib.sha256(Path(__file__).read_bytes()+hashcode.encode()).hexdigest()
@torch.no_grad()
def process(split,r):
    k=r['scene']
    loc=out/k
    folder=base/k
    src,tra,_=inputs(folder,k)
    test=split=='review'
    tk=f.start('transfer',5200)
    _,b,d,a,gen,held=(cf.paths if split=='structure' else f.paths)(r['n'],test)
    K,T,m,F,A,need,_,U,_=maps(folder,loc,src,tra)
    src0=f.rgb(loc/'wide.png')
    for name in extra:
        pt=folder/'Uniform.pt' if name!='PlainPlus' else loc/'wide.pt'
        pc=torch.load(pt,map_location='cuda',weights_only=True)
        R=f.render(pc,K,T).clamp(0,1).permute(1,2,0).cpu().numpy()
        b0,eta,tag,radius=spec
        if name=='EqualLocal':b0=0.
        if name=='EqualBase':eta=0.
        color,w=comp(R,U,F,A,need,m,src0,(b0,eta,tag,radius))
        pack=K,T,m,color,color,np.zeros_like(color)
        model=make(pc,loc,a,pack,(1.,1.,0,True,'W'))
        saveviews(model,folder,r,a,held,name,gen)
        if split=='structure':
            e=next(row for row in cf.secondary() if row['scene']==k)
            f.save(f.render(model,np.array(e['K']),np.array(e['T'])),folder/'second'/(name+'.png'))
        torch.save({j:x.cpu() for j,x in model.items()},folder/(name+'.pt'))
    f.report(tk,folder/'post.json',scene=k,sha=sha_post,groups=extra,added=len(model['xyz'])-491520)
def audit(split):
    test=split=='review'
    with patch.object(f,'paths',cf.paths if split=='structure' else f.paths),patch.object(sc,'rows',lambda _:fx.track(split)):
        sc.score(test,extra,'post_'+split)
        if split=='structure':
            class Subpath:
                def __truediv__(self,rel):return base/rel/'second' if len(rel)==16 else base/rel
            with patch.object(sc,'rows',lambda _:cf.secondary()),patch.object(sc,'base',Subpath()):sc.score(False,extra,'post_extra')
    edges=[]
    for r in fx.track(split):
        k=r['scene']
        folder=base/k
        gt=read(root/'results/single15/review'/k/'GT.png' if test else folder/'GT.png')
        m=np.load(folder/'mask.npz')['unseen']
        for g in extra:edges.append(dict(scene=k,group=g,**stats(gt,read(folder/(g+'.png')),m)))
    dump(base/('post_'+split+'_edges.csv'),edges)
    import key20_album as al
    al.primary='--'
    for part in ['fresh','extra'] if split=='structure' else ['dev' if split=='dev' else 'test']:al.build(part,'EqualPlus')
if __name__=='__main__':
    fx.get()
    if sys.argv[1]=='run':
        for split in ['dev','structure','review']:
            for r in fx.track(split):process(split,r)
    else:
        for split in ['dev','structure','review']:audit(split)

