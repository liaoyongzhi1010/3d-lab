"""Disjoint structural cohort. The first image and poses are used up to final scoring."""
from key20_data import *
import key20_data as kd
import key20_video as vid
import io,gzip,pickle,tarfile,shutil
from PIL import Image,ImageDraw,ImageFont
from unittest.mock import patch
base=root/'results/detail20'
orig=base/'new'
out=base/'init'
out.mkdir(exist_ok=True)
def opts():return json.loads((base/'shortlist.json').read_text())
def setup():
    from detail20_new import entries
    meta=pickle.load(gzip.open(p.data/'test.pickle.gz'))
    needed={r['scene']:r for r in opts()}
    for sh,e in entries():
        k=e['key']
        if k not in needed:continue
        r=needed[k]
        m=meta[k]
        j=r['target']
        start=r['start']
        p.ids=range(len(m['poses']))
        E,T,K=p.camera(m)
        assert int(e['timestamps'][j])==r['timestamp']
        ix=np.array([start,j]+[start]*26)
        assert np.allclose(e['cameras'][ix,6:].numpy().reshape(-1,3,4),E[ix,:3],atol=1e-5)
        assert np.allclose(e['cameras'][ix,:4].numpy(),m['intrinsics'][ix,:4],atol=1e-5)
        E,K=E[ix],K[ix]
        T=E@np.linalg.inv(E[0])
        T[27]=T[1]
        folder=orig/k
        folder.mkdir(exist_ok=True)
        loc=out/k
        loc.mkdir(exist_ok=True)
        im=Image.open(io.BytesIO(e['images'][start].numpy().tobytes())).convert('RGB')
        wide=im.resize((568,320),Image.Resampling.LANCZOS,box=(.5,0,639.5,360))
        center=p.frame(e,start)
        wide.paste(center,(28,0))
        wide.save(loc/'wide.png')
        center.save(folder/'source.png')
        # Keep two true cameras plus padding for time-27 diagnostics.
        E[27],K[27],ix[27]=E[1],K[1],ix[1]
        np.savez(folder/'camera.npz',E=E,T=T,K=K,timestamps=m['timestamps'][ix],crop=p.A)
    with tarfile.open(p.data/'pcl.test.tar','r|') as ar:
        for member in ar:
            k=Path(member.name).name.split('.')[0]
            if k not in needed:continue
            m=pickle.loads(gzip.decompress(ar.extractfile(member).read()))
            a=np.load(orig/k/'camera.npz')
            E,K=a['E'][0],a['K'][0]
            ids=m['p3D_ids'][needed[k]['start']]
            xyz=m['xyz'][ids[ids>=0]]@E[:3,:3].T+E[:3,3]
            u,v,z=(xyz@K.T).T
            u,v=u/z,v/z
            uvz=np.stack([u,v,z],1)[(z>0)&(u>=.5)&(u<511.5)&(v>=.5)&(v<319.5)]
            np.save(orig/k/'source_calibration.npy',uvz)
            print(k,needed[k]['n'],len(uvz),flush=True)
            needed.pop(k)
            if not needed:break
    assert not needed
def valid():
    return [r for r in opts() if len(np.load(orig/r['scene']/'source_calibration.npy'))>=30]
def paths(n,test):
    r=next(r for r in opts() if r['n']==n)
    k=r['scene']
    b=orig/k/'init'
    a=np.load(b/'poses.npz')
    return k,b,None,a,[0],[]
def allrows():
    rr=[]
    for r in valid():
        k,b,_,a,_,_=paths(r['n'],False)
        i=r['frame']
        rr.append(dict(r,K=a['K'][i].tolist(),T=a['T'][i].tolist()))
    return rr
def init():
    import initialize as z,width_source as ws,hydra
    for r in valid():
        k=r['scene']
        b=orig/k/'init'
        if (b/'A.json').exists():continue
        with patch.multiple(z,paths=lambda _: (orig/k,b),gen=[0],held=[]):z.main(k)
        torch.cuda.empty_cache()
    with patch.object(f,'paths',paths),patch.object(ws,'out',out),patch.object(ws,'idx',lambda _:[r['n'] for r in valid()]):ws.init(False)
    rr=allrows()
    (orig/'eligible.json').write_text(json.dumps(rr,indent=2))
    for r in rr:
        k,b,_,a,_,_=paths(r['n'],False)
        loc=out/k
        K,T=np.array(r['K']),np.array(r['T'])
        folder=base/k
        folder.mkdir(exist_ok=True)
        pc=torch.load(loc/'wide.pt',map_location='cuda',weights_only=True)
        f.save(f.render(pc,K,T),folder/'W.png')
        z=np.load(loc/'wide_depth.npy')
        z[:,28:-28]=np.load(b/'depth_layers.npy')[0]
        _,seen,edge=project(f.rgb(loc/'wide.png'),z,a['K'][0],K,T)
        _,s,e=f.project(f.rgb(b/'source.png'),z[:,28:-28],a['K'][0],K,T)
        np.savez_compressed(folder/'mask.npz',original=~s&~e,visible=s&~e,unseen=~s&~e&~seen&~edge,edge=e)
    grid=Image.new('RGB',(3*512,len(rr)*320),'white')
    pen=ImageDraw.Draw(grid)
    for j,r in enumerate(rr):
        k=r['scene']
        folder=base/k
        m=np.load(folder/'mask.npz')['unseen']
        grid.paste(Image.open(orig/k/'source.png'),(0,j*320))
        grid.paste(Image.open(folder/'W.png'),(512,j*320))
        grid.paste(Image.fromarray(np.uint8(m)*255).convert('RGB'),(1024,j*320))
        pen.text((5,5+j*320),str(r['n'])+'   '+format(m.mean(),'.1%'),font=ImageFont.truetype('cache/priqa/sc.ttf',27),fill='red',stroke_width=1,stroke_fill='white')
    grid.resize((1152,len(rr)*240)).save(orig/'before.jpg',quality=94)
if __name__=='__main__':
    if sys.argv[1]=='setup':
        pool=json.loads((orig/'pool.json').read_text())
        choice=[dict(pool[int(j)],frame=1) for j in sys.argv[2:]]
        assert choice
        (base/'shortlist.json').open('x').write(json.dumps(choice,indent=2))
        setup()
    elif sys.argv[1]=='init':init()


