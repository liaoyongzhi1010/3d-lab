"""Isolate a local contradiction using controlled renders, never reported as Zero123++ outputs."""
import sys,json
from types import SimpleNamespace
import numpy as np, trimesh, open3d as o3
from PIL import Image
from mesh31 import source, OUT, DATA, folder, sha
from suite import cameras, mesh, record
from track_objects import parts
from mesh31_inspect import canonical, truth, load, renders, sections, rotation, distances, tile, grow
PLAN={'clean':[], 'single':[4], 'lower':[2,4,6], 'upper':[1,3,5], 'all':[1,2,3,4,5,6]}
def render(extra):
    shapes=parts(10)
    if extra:
        rot=trimesh.transformations.rotation_matrix(np.pi,[0,0,1])
        shapes+= [(m.copy().apply_transform(rot),col,4) for m,col,k in shapes if k==1]
    s=o3.t.geometry.RaycastingScene(nthreads=2)
    for m,_,_ in shapes:
        s.add_triangles(o3.core.Tensor(np.asarray(m.vertices,'f')),o3.core.Tensor(np.asarray(m.faces,'uint32')))
    out=[]
    for e,k in zip(*cameras()):
        y,x=np.mgrid[:320,:320].astype('f')+.5
        ray=np.stack([(x-160)/k[0,0],(y-160)/k[1,1],np.ones_like(x)],-1) @ e[:3,:3]
        origin=-(e[:3,:3].T @ e[:3,3])
        hit=s.cast_rays(o3.core.Tensor(np.concatenate([np.broadcast_to(origin,ray.shape),ray],-1)),nthreads=2)
        keep=np.isfinite(hit['t_hit'].numpy())
        ids=hit['geometry_ids'].numpy()[keep]
        normal=hit['primitive_normals'].numpy()[keep]
        shade=.72+.28*np.maximum(0,normal@np.array([.5,-.4,.76]))
        rgb=np.full((320,320,3),127,np.uint8)
        rgb[keep]=np.clip(np.array([c for _,c,_ in shapes])[ids]*shade[:,None],0,255)
        out.append(rgb)
    return np.stack(out)
def probe():
    src=source('S10','oracle')
    base=tile(src)
    assert np.array_equal(base,render(False)), 'base reference differs'
    four=render(True)
    diff=np.any(base!=four,axis=-1).sum((1,2))
    print('changed pixels per view',diff,flush=True)
    _,gt,_=truth('S10')
    rows=[];rec=[]
    for name,idx in PLAN.items():
        if name=='clean':
            d=folder('S10','oracle')
        else:
            d=OUT/'stress'/name
            d.mkdir(parents=True,exist_ok=True)
            arr=base.copy()
            for i in idx:arr[i-1]=four[i-1]
            path=d/'views.png'
            if not path.exists():
                Image.fromarray(arr.reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)).save(path)
            assert np.array_equal(tile(path),arr)
            args=SimpleNamespace(seed=42,amp=True,fusion=48,arm=name,out=d.parent,dest=d,image=DATA/'tracks3/10/input.png')
            record(args,'mesh',mesh)
        with np.load(d/'cameras.npz') as cam:rot=rotation(cam,{'view':cameras()[0]})
        geo,q,extent=canonical(load(d/'mesh.obj'),rot)
        cut=sections(geo,extent[2])
        vals=distances(q,gt)
        row=dict(tag=name,views=idx,counts=[v[1] for v in cut],centers30=cut[1][2],src=sha(d/'views.png'),mesh=sha(d/'mesh.obj'),**vals)
        print(name,row['counts'],vals['fscore'],flush=True)
        images=tile(d/'views.png')
        rows.append(np.hstack([grow(images[0]),grow(images[3])]+renders(geo,[(210,-22),(270,-48)])+[cut[1][0],cut[3][0]]))
        rec.append(row)
        Image.fromarray(np.vstack(rows)).save(OUT/'stress.jpg',quality=97,subsampling=0)
        (OUT/'stress.json').write_text(json.dumps(dict(rows=rec,changed_pixels=diff.tolist()),indent=2))
if __name__=='__main__':probe()
