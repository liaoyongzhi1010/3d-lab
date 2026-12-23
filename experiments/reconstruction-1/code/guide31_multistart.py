"""Four image-only starting poses. Select lowest input reprojection error before reading GT."""
from guide31_fit import fit,paths,cameras,np,o3,sys,json

def run(code):
    src,_,d=paths(code)
    results=[fit(src,None,init_angle=t) for t in (.15,.45,.75,1.05)]
    obj,meta=min(results,key=lambda candidate:candidate[1]['leg_error'])
    scene=o3.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3.core.Tensor(np.asarray(obj.vertices,'f')),o3.core.Tensor(np.asarray(obj.faces,'uint32')))
    e,k=cameras()
    mask=np.array([np.isfinite(scene.cast_rays(scene.create_rays_pinhole(o3.core.Tensor(a),o3.core.Tensor(b),320,320),nthreads=2)['t_hit'].numpy()) for a,b in zip(k,e)])
    gt=np.load(d/'eval.npz')['mask']
    iou=float(((mask & gt).sum((1,2))/(mask|gt).sum((1,2))).mean())
    info=dict(iou=iou,selected=meta,errors=[x['leg_error'] for _,x in results])
    (d/'multistart.json').write_text(json.dumps(info))
    print(code,round(iou,4),round(meta['leg_error'],4),flush=True)

if __name__=='__main__':
    for c in sys.argv[1:]:run(c)
