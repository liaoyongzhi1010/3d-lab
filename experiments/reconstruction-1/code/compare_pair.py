"""Contact sheets from original model outputs. All three meshes share cameras and size convention."""
import json
import sys

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
from score import LAB, ROOT

OUT = ROOT/'report'/'cases'
OUT.mkdir(exist_ok=True, parents=True)
W = 360


def renders(path, rot):
    m = trimesh.load(path, force='mesh', process=False, skip_materials=True)
    pts = trimesh.sample.sample_surface(m, 50000, seed=1712)[0] @ rot.T
    lo, hi = np.quantile(pts, [.01, .99], axis=0)
    verts = (m.vertices @ rot.T - (lo+hi)/2) / (hi-lo).max()
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.core.Tensor(verts.astype('f')), o3d.core.Tensor(m.faces.astype('uint32')))
    images = []
    for pos in [(.25, .01, 2.46), (-1.5, -1.65, 1.15)]:
        eye = np.array(pos, dtype='f')
        forward = -eye/np.linalg.norm(eye)
        right = np.cross(forward,[0.,0.,1.])
        right /= np.linalg.norm(right)
        down = np.cross(forward,right)
        y,x = (np.mgrid[:W,:W]+.5-W/2) / (W/2/np.tan(np.deg2rad(18)))
        d = forward + x[...,None]*right + y[...,None]*down
        rays = o3d.core.Tensor(np.concatenate([np.broadcast_to(eye,d.shape),d],axis=-1).astype('f'))
        hit = scene.cast_rays(rays, nthreads=2)
        surface = np.isfinite(hit['t_hit'].numpy())
        normals = hit['primitive_normals'].numpy()
        normals = np.where((normals*eye).sum(-1,keepdims=True)<0, -normals, normals)
        light = eye/np.linalg.norm(eye) + [.35,-.3,.7]
        intensity = .32+.66*np.maximum(normals @ (light/np.linalg.norm(light)), 0)
        rgb = np.full((W,W,3), 255, dtype='uint8')
        rgb[surface] = (intensity[surface,None]*[211,226,242]).astype('uint8')
        images.append(rgb)
    return np.vstack(images)


def compare(fold, name, seed, arm, tag):
    base = ROOT/fold/name
    panels = [renders(LAB/'datasets/gso'/name/'model.obj', np.eye(3))]
    views = []
    metrics = []
    for method in ('A',arm):
        folder = base/method/str(seed)
        fusion = folder/'fusion48'
        row = json.loads((fusion/'scores.json').read_text())
        assert (row['object'],row['arm'],row['seed']) == (name,method,seed)
        panels.append(renders(fusion/'mesh.obj', np.array(row['rotation'])))
        views.append(np.array(Image.open(folder/'views.png').convert('RGB')))
        meta = json.loads((folder/'generate.json').read_text())
        assert meta['input_sha256'] == json.loads((base/'predict.json').read_text())['input_sha256']
        metrics.append([round(row[m],5) for m in ('fscore','cd','iou','consistency')])
    Image.fromarray(np.hstack(panels)).save(OUT/(tag+'.jpg'), quality=94, subsampling=0)
    Image.fromarray(np.hstack(views)).save(OUT/(tag+'-views.jpg'), quality=92, subsampling=0)
    print(tag, name, seed, arm, metrics, flush=True)


if __name__=='__main__':
    for row in sys.argv[1:]:
        fold, name, seed, arm, tag = row.split(':')
        compare(fold, name, int(seed), arm, tag)
