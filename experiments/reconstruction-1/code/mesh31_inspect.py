"""Measure meshes after the pipeline's camera-only rotation. No ICP or manual alignment."""
import csv, json, sys
import cv2, trimesh, open3d as o3
import numpy as np
from PIL import Image
from mesh31 import OUT, CASES, LAB, ROOT, DATA, folder, tags, source, sha
from pipeline import cameras
from score import rotation, distances
cv2.setNumThreads(1)
W=400
def load(p):return trimesh.load(p,force='mesh',process=False,skip_materials=True)

def canonical(mesh,rot):
    pts=trimesh.sample.sample_surface(mesh,50000,seed=1712)[0] @ rot.T
    lo,hi=np.quantile(pts,[.01,.99],axis=0)
    size=(hi-lo).max()
    center=(hi+lo)/2
    mesh.vertices=(mesh.vertices @ rot.T-center)/size
    return mesh,(pts-center)/size,(hi-lo)/size

def truth(code):
    if code[0]=='S':
        from track_objects import parts
        t=trimesh.util.concatenate([x for x,c,k in parts(int(code[1:]))])
    else:t=load(LAB/'datasets/gso'/CASES[code][1]/'model.obj')
    return canonical(t,np.eye(3))

def renders(m,angles):
    s=o3.t.geometry.RaycastingScene(nthreads=2)
    s.add_triangles(o3.core.Tensor(np.asarray(m.vertices,'f')),o3.core.Tensor(np.asarray(m.faces,'uint32')))
    y,x=(np.mgrid[:W,:W]+.5-W/2)/(W*.785)
    out=[]
    for az,el in np.deg2rad(angles):
        ca,sa,ce,se=np.cos(az),np.sin(az),np.cos(el),np.sin(el)
        eye=np.array([ca*ce,sa*ce,se])
        right=np.array([-sa,ca,0])
        down=np.cross(-eye,right)
        start=2*eye+x[...,None]*right+y[...,None]*down
        rays=np.concatenate([start,np.broadcast_to(-eye,start.shape)],axis=2).astype('f')
        hit=s.cast_rays(o3.core.Tensor(rays),nthreads=2)
        vis=np.isfinite(hit['t_hit'].numpy())
        norm=hit['primitive_normals'].numpy()[vis]
        norm=np.where((norm@eye[:,None])<0,-norm,norm)
        key=eye-.54*right-.70*down
        bright=.28+.71*np.clip(norm@(key/np.linalg.norm(key)),0,1)
        im=np.full((W,W,3),247,np.uint8)
        im[vis]=np.clip(bright[:,None]*[191,211,231],0,255)
        out.append(im)
    return out

def sections(m,height):
    # Plane outlines only. A broken or merged profile need not represent one leg.
    out=[]
    for pc in [20,30,40,50]:
        z=(pc/100-.5)*height
        lines=trimesh.intersections.mesh_plane(m,[0,0,1],[0,0,z])
        grid=np.zeros((W,W),np.uint8)
        if len(lines):
            xy=(lines[:,:,:2]*[W*.785,-W*.785]+W/2).round().astype(np.int32)
            cv2.polylines(grid,list(xy),False,255,2)
        k,labels,stats,cent=cv2.connectedComponentsWithStats(grid)
        ids=[j for j in range(1,k) if stats[j,-1]>=55 and max(stats[j,2:4])>=10]
        im=np.full((W,W,3),247,np.uint8)
        im[grid>0]=[159,161,163]
        im[np.isin(labels,ids)]=[16,86,121]
        out.append((im,len(ids),[cent[j].round(1).tolist() for j in ids]))
    return out

def tile(f):
    return np.asarray(Image.open(f).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
def grow(a):return np.array(Image.fromarray(a).resize((W,W),Image.Resampling.LANCZOS))
def case(code):
    g,n,_=CASES[code]
    ref=Image.open(ROOT/g/n/'reference.png')
    bg=Image.new('RGB',ref.size,(127,)*3)
    bg.paste(ref,mask=ref.getchannel('A'))
    ref=grow(np.asarray(bg))
    t,gt,height=truth(code)
    legs=code.startswith('S')
    angles=([(210,-22),(270,-48),(270,-90)] if legs else
            [(30,32),(270,60),(270,90)] if code in ('G72','G71') else
            [(30,30),(90,-30),(270,90)] if code=='G61' else [(30,30),(90,0),(210,10)])
    frames=[3,1] if legs else [0,4] if code!='G10' else [1,2]
    rows=[];info=[];slices=[]
    for tag in ['truth']+tags(code):
        src=source(code,'oracle' if tag=='truth' else tag)
        if tag=='truth':
            geo=t;extent=height
            row=dict(tag=tag,src=sha(src),fscore=None)
        else:
            d=folder(code,tag)
            if not (d/'mesh.json').is_file():continue
            assert sha(src)==sha(d/'views.png')
            with np.load(d/'cameras.npz') as cam:
                rot=rotation(cam,{'view':cameras()[0]})
            geo,q,extent=canonical(load(d/'mesh.obj'),rot)
            row=dict(tag=tag,src=sha(src),mesh=sha(d/'mesh.obj'),**distances(q,gt))
        x=tile(src)
        strip=[ref]+[grow(x[j]) for j in frames]+renders(geo,angles)
        if legs:
            cut=sections(geo,extent[2])
            row.update(counts=[p[1] for p in cut],centers30=cut[1][2])
            strip.append(cut[1][0])
            slices.append(np.hstack([p[0] for p in cut]))
        rows.append(np.hstack(strip))
        info.append(row)
        print(code,tag,round(row['fscore'] or 0,4),row.get('counts'),flush=True)
    Image.fromarray(np.vstack(rows)).save(OUT/(code+'.jpg'),quality=97,subsampling=0)
    if legs:Image.fromarray(np.vstack(slices)).save(OUT/(code+'-cuts.png'))
    (OUT/(code+'.json')).write_text(json.dumps(dict(obj=n,frames=frames,angles=angles,rows=info),indent=2))
if __name__=='__main__':
    for code in sys.argv[1:] or CASES:case(code)
