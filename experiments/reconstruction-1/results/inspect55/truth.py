"""Evaluation-only ground truth; no modifications to TGS. Must run after input staging."""
from mv41_base import *
from pipeline import cameras
from ch42_shapes import SETS,specs,scene_of,cast
def target(i,rec,dev):
    out=Path('data')/i
    E,K=cameras()
    if i.startswith('N') or i.startswith('H'):
        kind=(SETS if i[0]=='H' else specs)[int(i[1:])-1]
        scene,colors=scene_of(kind)
        A=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]],dtype='f')
        source,_=cast(scene,colors,A,cameras(size=640)[1][0],640)
        assert np.array_equal(source,np.asarray(Image.open(out/'input.png').convert('RGBA'))),i
        z=np.stack([cast(scene,colors,e,k,320)[1] for e,k in zip(E,K)])
        info=dict(source='procedural',shape=kind,check='exact input RGBA and camera ray cast')
    else:
        if dev:
            f=R/'report/depth35'/('W116' if i=='X080' else 'W118')/'gt.npz'
            im=LAB/'datasets/pilot-v1/visible31'/('116' if i=='X080' else '118')/'input.png'
        else:
            f=LAB/'datasets/pilot-v1'/rec['path']/'gt.npz';im=f.parent/'input.png'
        assert sha(im)==sha(out/'input.png')
        with np.load(f) as a:
            assert np.allclose(E,a['view']) and np.allclose(K,a['K'])
            z=np.where(a['mask'].astype(bool),a['depth'],0)
        info=dict(source=str(f.relative_to(LAB)),sha=sha(f),check='matched input and all six camera matrices')
    if dev:
        old=Path(os.environ['PRE'])/i/'gt-mask.png'
        assert np.array_equal(grid(old)[...,0]>0,z>0),i
    assert z.shape==(6,320,320) and np.isfinite(z).all() and (z>=0).all() and (z>0).any()
    np.savez_compressed(out/'truth.npz',gt=np.ascontiguousarray(z,dtype='<f4'),view=E,K=K)
    dump(out/'truth.json',dict(id=i,archive=sha(out/'truth.npz'),input=sha(out/'input.png'),**info))
    print(i,round(float(z[z>0].min()),3),round(float(z.max()),3),flush=True)
if __name__=='__main__':
    for group in sys.argv[1:]:
        for i,r in read(Path(group+'.json')).items():target(i,r,group=='dev')
