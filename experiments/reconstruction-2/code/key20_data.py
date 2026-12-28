"""Frozen 20 degree development cameras, no reference RGB used in fitting."""
from width_masks import out,f,root,idx,project
import numpy as np,json,sys,torch,cv2,hashlib,time
from pathlib import Path
import prepare as p
base=root/'results/key20'
base.mkdir(exist_ok=True)
def rows(test):
    return [r for r in json.loads(((root/'results/single15/review/cameras.json') if test else base/'dev20.json').read_text()) if r['frame']>0]
def select():
    import gzip,pickle
    meta=pickle.load(gzip.open(p.data/'test.pickle.gz'))
    rr=[]
    for n in idx(False):
        k,b,d,a,gen,held=f.paths(n,False)
        m=meta[k]
        p.ids=range(len(m['poses']))
        E,T,K=p.camera(m)
        T[:,:3,3]*=a['scale']
        assert np.allclose(a['T'],T[:gen[-1]+1]) and np.allclose(a['K'],K[:gen[-1]+1])
        deg=np.degrees(np.arccos(np.clip((np.trace(T[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
        ids=[j for j in range(gen[-1]+1,len(T)) if abs(deg[j]-20)<=.5]
        r=dict(n=n,scene=k,end=gen[-1],frame=-1,maxdeg=float(deg.max()))
        if ids:
            i=min(ids,key=lambda j:abs(deg[j]-20))
            r.update(frame=i,angle=float(deg[i]),K=K[i].tolist(),T=T[i].tolist(),timestamp=int(m['timestamps'][i]))
        rr.append(r)
        print(k,r['frame'],r.get('angle'),r['maxdeg'])
    (base/'dev20.json').open('x').write(json.dumps(rr,indent=2))
def ref():
    from PIL import Image
    for r in rows(False):
        k=r['scene']
        folder=base/k
        folder.mkdir(exist_ok=True)
        i=r['frame']
        assert i>r['end']
        e=next(e for e in torch.load(p.data/f'test{f.dev_tracks[r["n"]][1]}.torch',weights_only=True,map_location='cpu') if e['key']==k)
        assert int(e['timestamps'][i])==r['timestamp']
        p.frame(e,i).save(folder/'GT.png')
        del e
def prepare(r,test):
    k,b,d,a,gen,held=f.paths(r['n'],test)
    assert k==r['scene'] and r['frame']>gen[-1]
    loc=out/k
    folder=base/k
    folder.mkdir(exist_ok=True)
    f.check(b,a,gen,held)
    K,T=np.array(r['K']),np.array(r['T'])
    z=np.load(loc/'wide_depth.npy')
    z[:,28:-28]=np.load(b/'depth_layers.npy')[0]
    _,seen,edge=project(f.rgb(loc/'wide.png'),z,a['K'][0],K,T)
    _,s,e=f.project(f.rgb(b/'source.png'),z[:,28:-28],a['K'][0],K,T)
    masks=dict(original=~s&~e,visible=s&~e,unseen=~s&~e&~seen&~edge,edge=e)
    if test:
        old=np.load(loc/'masks'/('%02d.npz'%r['frame']))
        for j,v in masks.items():assert np.array_equal(old[j],v)
    np.savez_compressed(folder/'mask.npz',**masks)
    return k,b,a,gen,loc,folder,K,T
def path(loc,g):
    return loc/'wide.pt' if g=='W' else loc/g/'final.pt'
@torch.no_grad()
def anchors(test):
    f.start('load',6500)
    for r in rows(test):
        k,b,a,gen,loc,folder,K,T=prepare(r,test)
        for g in ['W','Equal','Mix','A','B']:
            fn={'A':b/'layers.pt','B':b/'single'/('B_60' if test else 'B_32')/'final.pt'}.get(g,path(loc,g))
            pc=torch.load(fn,map_location='cuda',weights_only=True)
            f.save(f.render(pc,K,T),folder/(g+'.png'))
        print('anchors',k)
if __name__=='__main__':
    if sys.argv[1]=='select':select();ref()
    else:anchors(sys.argv[1]=='test')

