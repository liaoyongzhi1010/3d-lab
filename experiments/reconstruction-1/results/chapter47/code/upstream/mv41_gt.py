"""Isolated held-out RGB rendering. No import of this module by any generation stage."""
from mv41_base import *
from pipeline import cameras
def target(c):
    d=D/c;info=read(d/'source.json')
    path=LAB/'datasets/pilot-v1'/info['split']/info['object']
    if (path/'eval_rgb.npy').exists():
        arr=np.load(path/'eval_rgb.npy')
        check='cached six RGB renders'
        assert sha(path/'input.png')==sha(d/'input.png')
    else:
        from render_gso import load_mesh,render
        src=LAB/'datasets/gso'/info['object']
        data=load_mesh(src/'model.obj')
        tex=np.asarray(Image.open(src/'texture.png').convert('RGB'))
        def cast(e,k,n):
            z,m,uv,_,_=render(data,e,k,n)
            ij=(np.clip(uv,0,1)*(np.array(tex.shape[1::-1])-1)).round().astype(int)
            out=np.full((n,n,3),127,np.uint8)
            out[m]=tex[tex.shape[0]-1-ij[:,1],ij[:,0]]
            return out,m
        with np.load(path/'gt.npz') as g:
            print(c,g.files,flush=True)
            a,k=cameras()
            assert np.allclose(a,g['view']) and np.allclose(k,g['K'])
            srcview=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]],dtype='f')
            rgb,m=cast(srcview,cameras(size=640)[1][0],640)
            source=np.array(Image.open(d/'input.png').convert('RGBA'))
            assert np.array_equal(m,source[...,3]>127) and np.array_equal(rgb[m],source[m,:3]),c
            arr=[]
            for j,(v,intr) in enumerate(zip(a,k)):
                x,mask=cast(v,intr,320)
                assert np.array_equal(mask,g['mask'][j]),(c,j)
                arr.append(x)
            arr=np.stack(arr)
            check='re-rendered GSO, source RGB and all six silhouettes exactly checked'
    assert arr.shape==(6,320,320,3)
    p=d/'GT.png';pack(arr).save(p);split(p)
    dump(d/'GT.json',dict(origin=check,rgb=sha(p),object=info['object']))
if __name__=='__main__':
    errors=[]
    for c in sys.argv[1:] or CASES:
        try:target(c)
        except Exception as e:errors.append([c,repr(e)])
    print('errors',errors);assert not errors
