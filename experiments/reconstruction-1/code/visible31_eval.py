"""Paired unconditioned / GT-RGB reconstructions. Keep the original generation unchanged."""
import json, shutil, sys
import numpy as np
import trimesh,open3d as o3,torch
from PIL import Image
import mesh31 as m
from visible31 import DATA, ROOT, F, SPLIT, shapes
from mesh31_inspect import load,canonical,rotation,cameras,renders,distances,tile
from track_screen import rgb
NAMES={'G17':('repairpool','BUNNY_RATTLE'),'G49':('evaluation','TURBOPROP_AIRPLANE_WITH_PILOT'),'G66':('openings','Shurtape_Tape_Purple_CP28')}
def setup(c,seed):
    if c.startswith('W'):m.CASES[c]=(SPLIT,c[1:],[seed])
    elif c in NAMES:m.CASES[c]=(*NAMES[c],[seed])
    g,n,_=m.CASES[c]
    folder=F/(c+'-'+str(seed))
    folder.mkdir(parents=True,exist_ok=True)
    if c.startswith('W'):
        gt=np.load(DATA/g/n/'eval_rgb.npy')
        dst=m.OUT/c/'oracle/source.png'
        dst.parent.mkdir(exist_ok=True,parents=True)
        x=gt.reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)
        if dst.exists():assert np.array_equal(np.asarray(Image.open(dst)),x)
        else:Image.fromarray(x).save(dst)
        mesh=trimesh.util.concatenate([t for t,col,k in shapes(int(n))])
    else:
        mesh=load(m.LAB/'datasets/gso'/n/'model.obj')
    ref=ROOT/g/n/'reference.png'
    shutil.copyfile(DATA/g/n/'input.png',folder/'input.png')
    rgb(ref).resize((320,320),Image.Resampling.LANCZOS).save(folder/'ref.png')
    for a,name in [('A'+str(seed),'A'),('oracle','GT')]:
        source=m.source(c,a)
        shutil.copyfile(source,folder/(name+'.png'))
    return folder,mesh,n
def open_fraction(mesh):
    s=o3.t.geometry.RaycastingScene(nthreads=1)
    s.add_triangles(o3.core.Tensor(np.asarray(mesh.vertices,'f')),o3.core.Tensor(np.asarray(mesh.faces,'uint32')))
    y,x=np.mgrid[-.13:.131:.002,-.13:.131:.002]
    r=x*x+y*y<.12**2
    rays=np.stack([x,y,x*0+1,0*x,0*x,0*x-1],-1)[r].astype('f')
    hit=s.cast_rays(o3.core.Tensor(rays),nthreads=1)['t_hit'].numpy()
    return [int(np.sum(~np.isfinite(hit))),int(len(hit))]
def case(key):
    code,_,s=key.partition('-')
    seed=int(s or 42)
    dst,t,name=setup(code,seed)
    raw,pts,_=canonical(t,np.eye(3))
    angles=[(0,0),(30,30),(150,30),(210,-20),(330,-20),(270,30),(0,85),(90,0)]
    rows=[]
    for tag in ['truth','A'+str(seed),'oracle']:
        row={'tag':tag}
        if tag=='truth':geo=raw
        else:
            m.run(code,tag)
            p=m.folder(code,tag)
            assert m.sha(p/'views.png')==m.sha(m.source(code,tag))
            with np.load(p/'cameras.npz') as cam:rot=rotation(cam,{'view':cameras()[0]})
            geo,q,_=canonical(load(p/'mesh.obj'),rot)
            row.update(mesh=m.sha(p/'mesh.obj'),**distances(q,pts))
            # Preserve individual segmentation masks for checking foreground removal.
            a=np.hstack([np.asarray(Image.open(p/f'view-{i}.png'))[...,3] for i in range(6)])
            Image.fromarray(a).save(dst/(tag+'-alpha.png'))
        if code in ('G61','G66'):row['open_rays']=open_fraction(geo)
        Image.fromarray(np.hstack(renders(geo,angles))).save(dst/(tag+'-mesh.png'))
        geo.export(dst/(tag+'.ply'))
        rows.append(row)
    info=dict(code=code,object=name,seed=seed,steps=36,angles=angles,rows=rows,
              hashes={f.name:m.sha(f) for f in dst.glob('*.png')})
    (dst/'data.json').write_text(json.dumps(info,indent=2))
    print('DONE',key,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for key in sys.argv[1:]:case(key)
