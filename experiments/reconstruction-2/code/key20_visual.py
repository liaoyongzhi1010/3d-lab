"""Separate edge sensitivity protocol. Frozen prior to examining the new reference photos."""
from key20_sparse import *
import key20_final as fx
import key20_ref as cf
from key20_frame import closure
from key20_summary import stats
import key20_album as album
import key20_score as score
import key20_size as zs
from region500_metrics import load as tab
from key20_fit import make
extra=['Direction','Shape','Rail']
sha_v=hashlib.sha256(Path(__file__).read_bytes()+ecd.encode()+digest_sparse.encode()).hexdigest()
lock2=base/'visual.json'
def freeze():
    # Pick directions with F1 above either baseline, LPIPS and PSNR improvements, maximize SSIM.
    ff={r['group']:float(r['f1']) for r in tab(base/'sparse_dev_edge_macro.csv')}
    ref={r['group']:r for r in tab(base/'training_macro.csv') if r['region']=='unseen' and r['view']=='outer'}
    edge=max(float(r['f1']) for r in tab(base/'training_edge_macro.csv') if r['region']=='unseen' and r['group'] in ['Uniform','W'])
    eligible=[r for r in tab(base/'sparse_dev_macro.csv') if r['region']=='unseen' and ff[r['group']]>edge and all(float(r[m])*s>float(ref[b][m])*s for m,s in [('psnr',1),('lpips',-1)] for b in ('Uniform','W'))]
    best=max(eligible,key=lambda r:float(r['ssim']))['group']
    assert best=='Concur'
    assert not (base/'structure_complete').exists() and not (base/'review_complete').exists()
    lock2.open('x').write(json.dumps(dict(sha=sha_v,variants=extra,direction=best,choice=sparse[best],strength=candidates['Shape'],
        purpose='Exploratory edge comparison. No replacement of the main method or change to the primary cohort.'),indent=2))
@torch.no_grad()
def fitrow(split,r):
    k=r['scene']
    test=split=='review'
    folder=base/k
    with patch.object(f,'paths',cf.paths if split=='structure' else f.paths):
        apply_sparse(test,r,{'Direction':sparse['Concur']},True)
        apply(test,r,{'Shape':candidates['Shape']},True)
        _,b,d,a,gen,held=f.paths(r['n'],test)
        src,tra,_=inputs(folder,k)
        loc=out/k
        W=load(loc)
        detected=False
        tick=f.start('projection',5500)
        # Use only geometry in the last four synthetic views to test for a supported repeated opening.
        for j in [24,23,22,21]:
            K,T=tra['K'][j],tra['T'][j]
            im=f.render(W,K,T).permute(1,2,0).clamp(0,1).cpu().numpy()
            m=np.load(src/f'{j:02}.npz')['unseen']
            for smooth in [0,.65,1.]:
                w=np.rint(im*255)/255
                if smooth>0:w=cv2.GaussianBlur(w,(0,0),smooth)
                col,detected=closure(w,m)
                if detected:break
            if detected:break
        if detected:
            pc=torch.load(folder/'Blend.pt',weights_only=True,map_location='cuda')
            model=make(pc,loc,a,(K,T,m,col,col,np.zeros_like(col)),(1.,1.,0.,True,'W'))
        else:model=torch.load(folder/'Shape.pt',weights_only=True,map_location='cuda')
        saveviews(model,folder,r,a,held,'Rail',gen)
        torch.save({name:x.cpu() for name,x in model.items()},folder/'Rail.pt')
        f.report(tick,folder/'Rail.json',scene=k,group='Rail',sha=sha_v,detect=detected,j=j if detected else -1,added=len(model['xyz'])-491520)
    if split=='structure':
        cf.render18(next(q for q in cf.secondary() if q['scene']==k),extra)
    (folder/'visual_done').write_text(sha_v)
def draw(split):
    test=split=='review'
    title='vision_'+split
    with patch.object(f,'paths',cf.paths if split=='structure' else f.paths),patch.object(score,'rows',lambda _:fx.track(split)):
        score.score(test,extra,title)
        report(test,fx.track(split),extra,title,lambda r:fx.root/'results/single15/review'/r['scene']/'GT.png' if test else base/r['scene']/'GT.png')
        if split=='structure':
            class Subpath:
                def __truediv__(self,rel):return base/rel/'second' if len(rel)==16 else base/rel
            with patch.object(score,'rows',lambda _:cf.secondary()),patch.object(score,'base',Subpath()):
                score.score(False,extra,'vision_extra')
    dump(base/(title+'_rail.csv'),[dict(scene=r['scene'],**{j:str(json.loads((base/r['scene']/'Rail.json').read_text())[j]) for j in ['j','added','detect']}) for r in fx.track(split)])
    album.primary='--'
    for part in ['fresh','extra'] if split=='structure' else ['dev' if split=='dev' else 'test']:
        for g in extra:album.build(part,g)
    (base/(title+'_complete')).write_text(sha_v)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='freeze':freeze()
    else:
        assert json.loads(lock2.read_text())['sha']==sha_v
        split=sys.argv[2]
        if op=='fit':
            for r in fx.track(split):
                if fx.finished(r) and not (base/r['scene']/'visual_done').exists():fitrow(split,r)
        elif op=='draw':
            assert all((base/r['scene']/'visual_done').read_text()==sha_v for r in fx.track(split))
            draw(split)

