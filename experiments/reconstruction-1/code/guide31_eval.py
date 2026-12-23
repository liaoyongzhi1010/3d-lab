"""GT access for scoring and a separately named oracle-depth upper reference."""
import json,sys,shutil,numpy as np,cv2,trimesh,open3d as o3
from PIL import Image
from guide31 import paths,ROOT,sha,record,torch,S
from mesh31_inspect import load,canonical,cameras,rotation,renders,distances
from visible31 import shapes
from pipeline import mesh,encode
def stack(x):
    return np.ascontiguousarray(x.reshape(3,2,320,320,-1).transpose(0,2,1,3,4).reshape(960,640,-1))
def gtd(c,d,img):
    E,K=cameras()
    if c.startswith('W'):
        sc=o3.t.geometry.RaycastingScene(nthreads=2)
        for t,col,k in shapes(int(c[1:])):
            sc.add_triangles(o3.core.Tensor(np.asarray(t.vertices,'f')),o3.core.Tensor(np.asarray(t.faces,'uint32')))
        z=[]
        for e,k in zip(E,K):
            rays=sc.create_rays_pinhole(o3.core.Tensor(k),o3.core.Tensor(e),320,320)
            z.append(sc.cast_rays(rays,nthreads=2)['t_hit'].numpy())
        z=np.array(z);mask=np.isfinite(z);z[~mask]=0
        labels=np.load(img.parent/'eval_id.npy')
        assert not np.any((labels>0)&~mask)
    else:
        with np.load(img.parent/'gt.npz') as r:z,mask=r['depth'],r['mask']
    np.savez_compressed(d/'eval.npz',depth=z,mask=mask)
    encode(z,mask).save(d/'refdepth.png')
    scores={}
    for arm,file in [('SI','r18'),('fit','fit_input/r18')]:
        if not (d/file/'geometry.npz').exists():continue
        with np.load(d/file/'geometry.npz') as r:
            a=r['mask']
            vals=(a&mask).sum((1,2))/(a|mask).sum((1,2))
            scores[arm]=dict(iou=vals.tolist(),mean=float(vals.mean()))
    (d/'depth_scores.json').write_text(json.dumps(scores,indent=2))
    print('depth',c,scores,flush=True)
def holes(im):
    # Count enclosed background regions in the upper back projection, using the real triangle mesh.
    mask=np.all(im==247,axis=-1).astype('uint8')
    cnt,lab,st,cent=cv2.connectedComponentsWithStats(mask,connectivity=8)
    keep=[i for i in range(1,cnt) if st[i,0]>0 and st[i,1]>0 and st[i,-1]>=100 and cent[i,1]<195]
    return dict(apertures=len(keep),area=sum(int(st[i,-1]) for i in keep))
def run(c,arms):
    img,o,d=paths(c)
    prev=ROOT/'report/visible31'/(c+'-42')
    assert sha(d/'A.png')==sha(prev/'A.png') and sha(img)==sha(prev/'input.png')
    for f in ['GT.png','ref.png','truth-mesh.png','A42-mesh.png','oracle-mesh.png','data.json']:shutil.copyfile(prev/f,d/f)
    gtd(c,d,img)
    m=json.loads((prev/'data.json').read_text())
    gt=trimesh.util.concatenate([t for t,col,k in shapes(int(c[1:]))]) if c[0]=='W' else load(ROOT.parents[1]/'datasets/gso'/m['object']/'model.obj')
    _,pts,_=canonical(gt,np.eye(3))
    k=5 if c=='G17' else 7
    base={}
    for i,a in enumerate(['truth','A42','oracle']):
        f=d/(a+'-mesh.png')
        x=np.asarray(Image.open(f))[:,400*k:400*k+400]
        base[a]=dict(fscore=m['rows'][i].get('fscore'),**(holes(x) if c in ['W116','W117','W118','W119','W100','W101','W102','W103'] else {}))
    (d/'baseline.json').write_text(json.dumps(base,indent=2))
    for arm in arms:
        f=d/arm
        assert sha(d/(arm+'.png'))==sha(f/'views.png')
        if (d/(arm+'-score.json')).exists():continue
        record(S(seed=42,amp=True,fusion=48,arm=arm,out=d,dest=f,image=img),'mesh',mesh)
        with np.load(f/'cameras.npz') as cam:rot=rotation(cam,{'view':cameras()[0]})
        geo,q,_=canonical(load(f/'mesh.obj'),rot)
        geo.export(d/(arm+'.ply'))
        ims=renders(geo,m['angles'])
        Image.fromarray(np.hstack(ims)).save(d/(arm+'-mesh.png'))
        row=dict(arm=arm,views_sha=sha(f/'views.png'),mesh_sha=sha(f/'mesh.obj'),**distances(q,pts))
        if c in ['W116','W117','W118','W119','W100','W101','W102','W103']:row.update(holes(ims[k]))
        (d/(arm+'-score.json')).write_text(json.dumps(row,indent=2))
        print('MESH',c,arm,row['fscore'],row.get('apertures'),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    for code in sys.argv[2:]:run(code,[] if sys.argv[1]=='prep' else sys.argv[1].split(','))
