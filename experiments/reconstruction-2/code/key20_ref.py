"""Hold an additional 18-degree camera by poses and seal 20-degree evaluation until all fits are done."""
from key20_data import *
from key20_cohort import paths,orig
from key20_fresh import sel,lockfile
from unittest.mock import patch
from PIL import Image
aux=base/'sf18.json'
def select():
    result=[]
    for r in sel():
        k,b,d,a,gen,held=paths(r['n'],False)
        T=a['T']
        ang=np.degrees(np.arccos(np.clip((np.trace(T[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
        ids=[j for j in range(1,r['frame']) if abs(ang[j]-18)<=.5]
        if not ids:continue
        j=min(ids,key=lambda i:abs(ang[i]-18))
        tt=np.load(base/k/'sweep/poses.npz')['T']
        assert np.min(np.linalg.norm(tt-T[j],axis=(1,2)))>1.e-5
        result.append(dict(r,angle=float(ang[j]),frame=j,K=a['K'][j].tolist(),T=T[j].tolist(),timestamp=int(a['timestamps'][j])))
    aux.open('x').write(json.dumps(result,indent=2))
    print([(r['n'],r['frame'],r['angle']) for r in result])
def secondary():return json.loads(aux.read_text())
def folder(r):return base/r['scene']
def name(r):return folder(r)/'second'
@torch.no_grad()
def render18(r,methods):
    k,b,d,a,gen,held=paths(r['n'],False)
    dest=name(r)
    dest.mkdir(exist_ok=True)
    K,T=np.array(r['K']),np.array(r['T'])
    loc=out/k
    z=np.load(loc/'wide_depth.npy')
    z[:,28:-28]=np.load(b/'depth_layers.npy')[0]
    _,seen,edge=project(f.rgb(loc/'wide.png'),z,a['K'][0],K,T)
    _,s,e=f.project(f.rgb(b/'source.png'),z[:,28:-28],a['K'][0],K,T)
    np.savez_compressed(dest/'mask.npz',original=~s&~e,visible=s&~e,unseen=~s&~e&~seen&~edge,edge=e)
    for g in methods:
        fn=loc/'wide.pt' if g=='W' else folder(r)/(g+'.pt')
        pc=torch.load(fn,map_location='cuda',weights_only=True)
        f.save(f.render(pc,K,T),dest/(g+'.png'))
def reference(methods):
    from key20_pool import entries
    for rows0,fun in [(sel(),folder),(secondary(),name)]:
        for r in rows0:
            for g in methods:assert (fun(r)/(g+'.png')).is_file()
    for h,e in entries():
        for rows0,fun in [(sel(),folder),(secondary(),name)]:
            for r in rows0:
                if r['scene']!=e['key']:continue
                i=r['frame']
                assert int(e['timestamps'][i])==r['timestamp'] and h==r['shard']
                assert np.array_equal(np.asarray(p.frame(e,0)),np.asarray(Image.open(orig/e['key']/'source.png')))
                p.frame(e,i).save(fun(r)/'GT.png')
def audit(methods):
    import key20_score as s
    import key20_trust as t
    with patch.object(f,'paths',paths),patch.object(s,'rows',lambda _:sel()),patch.object(t,'rows',lambda _:sel()):
        s.score(False,methods,'structure',False)
        dump0=t.dump
        def freshdump(fn,rr):dump0(fn.with_name(fn.name.replace('dev_trust_','structure_trust_')),rr)
        with patch.object(t,'dump',freshdump):t.audit(False)
    class Subpath:
        def __truediv__(self,rel):
            return base/rel/'second' if len(rel)==16 else base/rel
    with patch.object(f,'paths',paths),patch.object(s,'rows',lambda _:secondary()),patch.object(s,'base',Subpath()):
        s.score(False,methods,'check18',False)
if __name__=='__main__':select()

