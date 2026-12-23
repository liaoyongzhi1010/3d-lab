"""Secondary checks and synchronized camera sweeps of the actual triangle meshes."""
import json,sys,cv2,numpy as np,trimesh,open3d as o3
from mesh31_inspect import OUT,folder,truth,load,canonical,rotation,cameras,renders,tile,grow,Image,sha
import mesh31_inspect as inspect
def geo(code,tag):
    if tag=='truth':return truth(code)[0]
    d=OUT/'stress'/tag if tag in ['single','lower','upper','all'] else folder(code,tag)
    with np.load(d/'cameras.npz') as c:rot=rotation(c,{'view':cameras()[0]})
    return canonical(load(d/'mesh.obj'),rot)[0]
def validate():
    d=json.loads((OUT/'stress.json').read_text())
    assert len(d['rows'])==5
    detail=[];rgb=[]
    for row in d['rows']:
        f=folder('S10','oracle') if row['tag']=='clean' else OUT/'stress'/row['tag']
        assert row['src']==sha(f/'views.png') and row['mesh']==sha(f/'mesh.obj')
        x=tile(f/'views.png')
        rgb.append(np.hstack(x))
    Image.fromarray(np.vstack(rgb)).save(OUT/'stress-input.jpg',quality=97,subsampling=0)
    for name in ('G61','G71','G72','G10'):
        for tag in ('truth','A42','oracle'):
            m=geo(name,tag)
            m.merge_vertices()
            m.remove_unreferenced_vertices()
            # Connected components via mesh edges, excluding isolated points.
            import scipy.sparse as sp
            v=m.edges
            adj=sp.coo_matrix((np.ones(len(v),np.uint8),(v[:,0],v[:,1])),shape=(len(m.vertices),)*2)
            _,ids=sp.csgraph.connected_components(adj,directed=False)
            num=np.bincount(ids[m.faces[:,0]])
            areas=np.bincount(ids[m.faces[:,0]],weights=m.area_faces)
            frac=np.sort(areas/areas.sum())[::-1][:5].round(5).tolist()
            item=dict(code=name,tag=tag,faces=len(m.faces),largest_area_fractions=frac)
            if name=='G61':
                scene=o3.t.geometry.RaycastingScene(nthreads=2)
                scene.add_triangles(o3.core.Tensor(np.asarray(m.vertices,'f')),o3.core.Tensor(np.asarray(m.faces,'uint32')))
                y,x=np.mgrid[-.13:.131:.002,-.13:.131:.002]
                x,y=x[x*x+y*y<.12**2],y[x*x+y*y<.12**2]
                rays=np.stack([x,y,x*0+1,0*x,0*x,0*x-1],1).astype('f')
                hit=scene.cast_rays(o3.core.Tensor(rays),nthreads=2)['t_hit'].numpy()
                item.update(central_rays=len(hit),fraction_open=float(np.mean(~np.isfinite(hit))))
            print(item,flush=True)
            detail.append(item)
    (OUT/'checks.json').write_text(json.dumps(detail,indent=2))
def sweep(code):
    inspect.W=320
    tags=['truth','A42','oracle']+(['lower','upper','all'] if code=='S10' else [])
    rows=[geo(code,t) for t in tags]
    for i,el in enumerate([-25,-66] if code.startswith('S') else [32,77]):
        imgs=[]
        for m in rows:
            imgs.append(np.hstack(renders(m,[(az,el) for az in range(0,360,15)])))
        Image.fromarray(np.vstack(imgs)).save(OUT/f'orbit-{code}-{i}.jpg',quality=90,subsampling=0)
        print(code,el,flush=True)
if __name__=='__main__':
    validate()
    for code in sys.argv[1:]:sweep(code)
