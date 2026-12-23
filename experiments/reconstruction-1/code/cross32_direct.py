"""Score the conservative volume as its own method, without any regenerated images."""
import json,torch
import numpy as np,trimesh as tm
from PIL import Image
from skimage.measure import marching_cubes
from cross32 import case,IDS,LAB
from cross32_fuse import run
from mesh31_inspect import canonical,load,renders,distances
from cross32_mesh import angles
from four_fuse import RES

def capture(c,arm,cloud):
    _,d=case(c)
    grid=np.zeros([RES]*3,dtype=bool)
    v=np.rint((cloud/.9+1)*RES/2-.5).astype(int)
    grid[tuple(v.T)]=True
    assert grid.sum()==len(cloud)
    xyz,faces,*_=marching_cubes(np.pad(grid,1).astype('f'),level=.5)
    geo=tm.Trimesh((xyz-.5)*1.8/RES-.9,faces,process=False)
    geo,q,_=canonical(geo,np.eye(3))
    ref,p,_=canonical(load(LAB/'datasets/gso'/IDS[c]/'model.obj'),np.eye(3))
    geo.export(d/(arm+'direct.ply'))
    Image.fromarray(np.hstack(renders(geo,angles))).save(d/(arm+'direct-mesh.png'))
    m=distances(q,p)
    (d/(arm+'direct.json')).write_text(json.dumps(m))
    print('DIRECT',c,arm,round(m['fscore'],4),flush=True)

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for c in IDS:run(c,capture)
