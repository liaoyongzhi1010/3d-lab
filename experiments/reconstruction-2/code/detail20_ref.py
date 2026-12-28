"""Pick auxiliary 18 degree camera by extrinsics only. Render first; decode GT in an offline job."""
import prepare as p
from detail20_run import base,rows,paths
from pathlib import Path
import gzip,pickle,numpy as np,torch,json,hashlib,sys
from PIL import Image
def digest(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def select():
    meta=pickle.load(gzip.open(p.data/'test.pickle.gz'))
    aux=[]
    for r in rows():
        k,b,_,a,_,_=paths(r['n'],False)
        m=meta[k];p.ids=range(len(m['poses']))
        E,_,K=p.camera(m)
        start=r['start'];end=r['target']
        T=E@np.linalg.inv(E[start])
        T[:,:3,3]*=a['scale']
        assert np.allclose(T[end],r['T']) and np.allclose(K[end],r['K'])
        ang=np.degrees(np.arccos(np.clip((np.trace(T[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
        i=min(range(min(start,end)+1,max(start,end)),key=lambda j:abs(ang[j]-18))
        tgen=np.load(base/k/'sweep/poses.npz')['T']
        gap=float(np.min(np.linalg.norm(tgen-T[i],axis=(1,2))))
        assert gap>1.e-5
        print(r['n'],i,ang[i],gap)
        aux.append(dict(r,angle=float(ang[i]),target=i,K=K[i].tolist(),T=T[i].tolist(),timestamp=int(m['timestamps'][i]),gap=gap))
    (base/'aux.json').open('x').write(json.dumps(aux,indent=2))
def aux():return json.loads((base/'aux.json').read_text())
def methods():return json.loads((base/'lock.json').read_text())['methods']
def render():
    from width_masks import project,f
    with torch.no_grad():
        for r in aux():
            k,b,_,a,_,_=paths(r['n'],False)
            folder=base/k
            if not (folder/'fitted.json').exists():continue
            dest=folder/'second'
            dest.mkdir(exist_ok=True)
            if (dest/'verify.json').exists():continue
            t=f.start('rerender',5500)
            K,T=np.array(r['K']),np.array(r['T'])
            loc=base/'init'/k
            z=np.load(loc/'wide_depth.npy')
            z[:,28:-28]=np.load(b/'depth_layers.npy')[0]
            _,seen,edge=project(f.rgb(loc/'wide.png'),z,a['K'][0],K,T)
            _,s,e=f.project(f.rgb(b/'source.png'),z[:,28:-28],a['K'][0],K,T)
            np.savez_compressed(dest/'mask.npz',original=~s&~e,visible=s&~e,unseen=~s&~e&~seen&~edge,edge=e)
            digests={}
            for g in methods():
                fn=loc/'wide.pt' if g=='W' else folder/(g+'.pt')
                pc=torch.load(fn,map_location='cuda',weights_only=True)
                f.save(f.render(pc,K,T),dest/(g+'.png'))
                # Confirm the main image comes from its actual saved 3D Gaussians.
                f.save(f.render(pc,a['K'][1],a['T'][1]),dest/(g+'_verify.png'))
                assert np.abs(np.array(Image.open(dest/(g+'_verify.png')),dtype=float)-np.array(Image.open(folder/(g+'.png')))).max()<=1
                digests[g]=[digest(folder/(g+'.png')),digest(dest/(g+'.png'))]
            f.report(t,dest/'verify.json',scene=k,hashes=digests)
def reference():
    lock=base/'lock.json'
    groups=methods()
    for r in rows():
        folder=base/r['scene']
        assert json.loads((folder/'fitted.json').read_text())['lock']==digest(lock)
        record=json.loads((folder/'second/verify.json').read_text())
        for g in groups:
            assert record['hashes'][g]==[digest(f/(g+'.png')) for f in [folder,folder/'second']]
    for r in rows():
        k=r['scene']
        e=next(e for e in torch.load(p.data/f"test{r['shard']}.torch",weights_only=True,map_location='cpu') if e['key']==k)
        _,b,_,_,_,_=paths(r['n'],False)
        assert np.array_equal(np.asarray(p.frame(e,r['start'])),np.asarray(Image.open(b/'source.png')))
        folder=base/k
        for item,dest in [(r,folder),(next(x for x in aux() if x['scene']==k),folder/'second')]:
            i=item['target']
            assert i!=r['start'] and int(e['timestamps'][i])==item['timestamp']
            gt=p.frame(e,i)
            if not (dest/'GT.png').exists():gt.save(dest/'GT.png')
            assert np.array_equal(gt,Image.open(dest/'GT.png'))
        print('verified',k)
if __name__=='__main__':{'select':select,'render':render,'reference':reference}[sys.argv[1]]()

