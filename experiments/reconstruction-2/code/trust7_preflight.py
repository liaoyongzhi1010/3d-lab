"""CPU only. Prepare a common-FOV generator comparison, without target photos.

T is relative world-to-camera in the archived scene units. Do not send it to
a generator until aligning its source depth scale. NPZ is intentionally not
the raw upstream CLI format, which would also re-estimate source intrinsics.
"""
from hq25_render import base,root,rows,Image,digest,np,json,B
import csv
def prepare(r,out):
    k=r['scene']
    p=base/k
    n=f"{r['n']:03d}"
    q=out/n
    q.mkdir(exist_ok=True)
    record=json.loads((p/'condition.json').read_text())
    assert record['pose_sha']==digest(p/'poses.npz')
    assert record['source_sha']==digest(p/'source.png')
    img=Image.open(p/'source.png').convert('RGB')
    assert img.size==(1024,576)
    # Same resize/round/crop as the pinned GenRec custom inference loader.
    h=round(576*616/1024); off=(h-336)//2
    img.resize((616,h),Image.Resampling.LANCZOS).crop((0,off,616,off+336)).save(q/'source.png')
    transform=np.array([[616/1024,0,0],[0,h/576,-off],[0,0,1.]])
    c=np.load(p/'poses.npz')
    indices=np.rint(np.linspace(0,24,8)).astype(int)
    T=c['T'][indices];K=c['center'][indices]
    Kg=transform@c['K'][indices]
    assert np.allclose(T[0],np.eye(4)) and np.allclose(T[-1],r['T'])
    assert np.allclose(K[-1],r['K'])
    assert np.allclose(Kg,(transform@B)@K)
    assert np.allclose(np.linalg.det(T[:,:3,:3]),1)
    # Center convention: top-left pixel center is (.5,.5).
    y,x=np.mgrid[0:320,0:512]
    P=np.stack((x+.5,y+.5,np.ones_like(y))).reshape(3,-1)
    G=transform@B@P
    valid=((G[0]>=.5)&(G[0]<=615.5)&(G[1]>=.5)&(G[1]<=335.5)).reshape(320,512)
    err=float(abs(np.linalg.solve(Kg[-1],G)-np.linalg.solve(K[-1],P)).max())
    assert err<1e-5
    np.savez_compressed(q/'calibration.npz',source_to_616=transform,K_616=Kg,
        K_common=K,common_to_616=transform@B,valid=valid,indices=indices,
        source_c2w=np.linalg.inv(T[:1]),target_c2w_scene_units=np.linalg.inv(T[1:]))
    yy,xx=np.where(valid)
    return dict(scene=k,name=n,angle=r['angle'],indices=' '.join(str(i) for i in indices),
        xmin=xx.min(),xmax=xx.max(),ymin=yy.min(),ymax=yy.max(),area=int(valid.sum()),
        max_ray_abs_error=err,source_sha=digest(q/'source.png'),input_pose_sha=record['pose_sha'])
if __name__=='__main__':
    out=root/'results/trust7/preflight'
    out.mkdir(exist_ok=True)
    recs=[prepare(r,out) for r in rows]
    with (out.parent/'calibration.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=recs[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(recs)
    print(len(recs),recs[-1])
