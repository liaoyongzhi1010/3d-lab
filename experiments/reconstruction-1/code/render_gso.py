"""Create fixed single-view inputs and separate diagnostic targets using CPU ray casting."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from pipeline import LAB, cameras, ANGLES, encode


def load_mesh(path):
    mesh = o3d.io.read_triangle_mesh(str(path), enable_post_processing=False)
    xyz = np.asarray(mesh.vertices)
    tri = np.asarray(mesh.triangles)
    uv = np.asarray(mesh.triangle_uvs).reshape(-1,3,2)
    assert len(uv) == len(tri) > 0
    center = (xyz.min(axis=0)+xyz.max(axis=0))/2
    scale = 1.05 / np.ptp(xyz,axis=0).max()
    xyz[:] = (xyz-center)*scale
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene,uv,center,scale


def render(data, view, K, size):
    scene,uv,center,scale = data
    y,x = np.mgrid[:size,:size].astype('f')+0.5
    camera = np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)
    # Directions have camera-z=1, so t_hit is optical depth, not Euclidean range.
    directions = camera @ view[:3,:3]
    origin = -(view[:3,:3].T @ view[:3,3])
    rays = np.concatenate([np.broadcast_to(origin,directions.shape),directions],-1)
    result = scene.cast_rays(o3d.core.Tensor(rays),nthreads=4)
    z = result['t_hit'].numpy()
    mask = np.isfinite(z)
    ids = result['primitive_ids'].numpy()[mask]
    bc = result['primitive_uvs'].numpy()[mask]
    weights = np.concatenate([1-bc.sum(1,keepdims=True),bc],1)
    coords = (uv[ids]*weights[...,None]).sum(1)
    return np.where(mask,z,0),mask,coords,center,scale


def prepare(row):
    src = LAB/'datasets/gso'/row['object_id']
    path = src/'model.obj'
    texture = src/'texture.png'
    for asset,key in [(path,'obj_sha256'),(texture,'texture_sha256')]:
        if hashlib.sha256(asset.read_bytes()).hexdigest()!=row[key]:
            raise ValueError(f'Asset mismatch: {asset}')
    dest=LAB/'datasets/pilot-v1'/row['split']/row['object_id']
    dest.mkdir(exist_ok=True,parents=True)
    v,k=cameras()
    data=load_mesh(path)
    # Positive X, near-horizontal source. Use the same pinhole geometry at double resolution.
    source=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]],dtype='f')
    intr=k[0].copy()
    intr[:2]*=2
    _,mask,uv,center,scale=render(data,source,intr,640)
    tex=np.asarray(Image.open(texture).convert('RGB'))
    rgb=np.zeros((640,640,4),np.uint8)
    ij=(np.clip(uv,0,1)*(np.array(tex.shape[1::-1])-1)).round().astype(int)
    rgb[mask,:3]=tex[tex.shape[0]-1-ij[:,1],ij[:,0]]
    rgb[mask,3]=255
    if not mask.any() or mask[[0,-1]].any() or mask[:,[0,-1]].any():
        raise ValueError(f'Framing error: {src}')
    Image.fromarray(rgb).save(dest/'input.png')
    depths,masks=[],[]
    for E,K in zip(v,k):
        z,m,*_=render(data,E,K,320)
        assert m.any() and not m[[0,-1]].any() and not m[:,[0,-1]].any(),src
        depths.append(z)
        masks.append(m)
    depth,mask=np.stack(depths),np.stack(masks)
    np.savez_compressed(dest/'gt.npz',depth=depth,mask=mask,view=v,K=k,
                        center=center,scale=scale,source=source,source_K=intr,angles=ANGLES)
    encode(depth,mask).save(dest/'gt-depth.png')
    print(row['split'],row['object_id'],int(mask.sum()),flush=True)


if __name__=='__main__':
    with (LAB/'datasets/gso/split.csv').open() as f:
        for row in csv.DictReader(f):
            prepare(row)
