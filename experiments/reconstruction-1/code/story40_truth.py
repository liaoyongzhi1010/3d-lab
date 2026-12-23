"""Evaluation-only GT and isolated intervention controls. Never read by the generator."""
from story40_run import *
from visible31 import shapes
from den39_reconstruct import ANGLES
from pipeline import cameras
from depth34_eval import pack
import open3d as o3

def rigs():
    e,k=cameras()
    more=[]
    for a,h in np.deg2rad(ANGLES):
        v=-np.array([np.cos(h)*np.cos(a),np.cos(h)*np.sin(a),np.sin(h)])
        x=np.cross([0.,0.,-1.],v);x/=np.linalg.norm(x)
        m=np.eye(4);m[:3,:3]=[x,np.cross(v,x),v];m[2,3]=2.
        more.append(m)
    return np.concatenate([e,np.asarray(more,'f')]),np.repeat(k[:1],9,axis=0)

def render(c,drop=None):
    scene=o3.t.geometry.RaycastingScene(nthreads=2)
    colors=[];ids=[]
    for mesh,col,j in shapes(int(c[1:])):
        if j==drop:continue
        scene.add_triangles(o3.core.Tensor(np.asarray(mesh.vertices,'f')),o3.core.Tensor(np.asarray(mesh.faces,'uint32')))
        colors.append(col);ids.append(j)
    est,ks=rigs()
    rgb=[];depth=[];labels=[]
    for e,k in zip(est,ks):
        y,x=np.mgrid[:320,:320].astype('f')+.5
        ray=np.stack([(x-160)/k[0,0],(y-160)/k[1,1],np.ones_like(x)],-1)@e[:3,:3]
        origin=-(e[:3,:3].T@e[:3,3])
        hits=scene.cast_rays(o3.core.Tensor(np.concatenate([np.broadcast_to(origin,ray.shape),ray],-1)),nthreads=2)
        z=hits['t_hit'].numpy();m=np.isfinite(z)
        obj=hits['geometry_ids'].numpy()[m]
        normals=hits['primitive_normals'].numpy()[m]
        shade=.72+.28*np.maximum(0,normals@np.array([.5,-.4,.76]))
        img=np.full((320,320,3),127,np.uint8)
        img[m]=np.clip(np.array(colors)[obj]*shade[:,None],0,255)
        label=np.zeros(m.shape,'uint8');label[m]=np.array(ids)[obj]
        rgb.append(img);depth.append(np.where(m,z,0));labels.append(label)
    return np.stack(rgb),np.stack(depth),np.stack(labels)

TESTS={'REF':[],**{'omit'+str(i):[i] for i in range(1,7)},'odd':[1,3,5],'even':[2,4,6],'all':[1,2,3,4,5,6]}
def main():
    e,k=rigs()
    for c in CASES:
        d=F/c
        rgb,z,labels=render(c)
        saved=np.load(DATA/'visible31'/c[1:]/'eval_rgb.npy')
        assert np.array_equal(saved,rgb[:6]),c
        np.savez_compressed(d/'truth.npz',view=e[:6],K=k[:6],mask=z[:6]>0,depth=z[:6],labels=labels[:6],novel=z[6:]>0,novel_labels=labels[6:])
        Image.fromarray(np.hstack(rgb[6:])).save(d/'novel.png')
        if c in CASES[:2]:
            gone=2 if c=='W116' else 3
            changed,_,_=render(c,gone)
        for key,views in TESTS.items():
            if key!='REF' and c not in CASES[:2]:continue
            img=rgb[:6].copy()
            for v in views:img[v-1]=changed[v-1]
            fp=d/(key+'.png')
            Image.fromarray(pack(img)).save(fp)
            write(fp.with_suffix('.json'),dict(rgb=sha(fp),missing_views=views,removed_id=gone if views else 0,
                  changed_pixels=(img!=rgb[:6]).any(-1).sum((1,2)).tolist(),kind='diagnostic'))
        print('MATCH',c,int((z>0).sum()),flush=True)
if __name__=='__main__':main()
