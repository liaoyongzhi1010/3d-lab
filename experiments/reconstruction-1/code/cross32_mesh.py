"""Matched reconstructions; ground truth is only opened after the model returns a mesh."""
import json,sys,time
import numpy as np
from PIL import Image
from cross32 import SEED,case,IDS,record,torch,sha,S,LAB
from pipeline import mesh
from mesh31_inspect import load,canonical,rotation,cameras,renders,distances
from four_way import verify
angles=[(0,0),(40,23),(90,0),(150,25),(220,-10),(300,30)]
def reconstruct(c,tag):
    inp,d=case(c)
    original='G' if tag=='Gmask' else tag
    src=d/original
    for _ in range(360):
        if (d/(original+'.png')).exists() and (src/'generate.json').exists():break
        time.sleep(3)
    assert verify(S(seed=SEED,arm=original,dest=src,image=inp))==sha(d/(original+'.png'))
    dest=d/tag/'fusion48'
    dest.mkdir(exist_ok=True,parents=True)
    if not (dest/'views.png').exists():(dest/'views.png').symlink_to(src/'views.png')
    assert sha(dest/'views.png')==sha(src/'views.png')
    a=S(image=inp,arm=tag,seed=42,amp=True,fusion=48,dest=dest,out=d)
    if tag=='Gmask':
        import rembg
        with np.load(d/'depth_G/r18/geometry.npz') as arr:keep=arr['mask']
        raw=rembg.remove
        cuts=[]
        def guided(im,session):
            im=raw(im,session=session)
            alpha=np.asarray(im)[...,3]
            adjusted=np.minimum(alpha,255*keep[len(cuts)].astype('uint8'))
            im.putalpha(Image.fromarray(adjusted))
            cuts.append(int(((alpha>127)&(adjusted<=127)).sum()))
            return im
        try:
            rembg.remove=guided
            record(a,'mesh',mesh)
        finally:rembg.remove=raw
        if cuts:
            assert len(cuts)==6
            (d/'removed.json').write_text(json.dumps(cuts))
    else:
        record(a,'mesh',mesh)
    with np.load(dest/'cameras.npz') as cam:rot=rotation(cam,{'view':cameras()[0]})
    geo,q,_=canonical(load(dest/'mesh.obj'),rot)
    geo.export(d/(tag+'.ply'))
    Image.fromarray(np.hstack(renders(geo,angles))).save(d/(tag+'-mesh.png'))
    ref,p,_=canonical(load(LAB/'datasets/gso'/IDS[c]/'model.obj'),np.eye(3))
    if not (d/'GT-mesh.png').exists():
        ref.export(d/'GT.ply')
        Image.fromarray(np.hstack(renders(ref,angles))).save(d/'GT-mesh.png')
    result=dict(id=c,object=IDS[c],tag=tag,sha256=sha(src/'views.png'),mesh_sha=sha(dest/'mesh.obj'),angles=angles,**distances(q,p))
    (d/(tag+'-mesh.json')).write_text(json.dumps(result,indent=2))
    print('MESH',c,tag,round(result['fscore'],4),flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    failed=[]
    for tag in sys.argv[1:]:
        for c in IDS:
            try:reconstruct(c,tag)
            except Exception:
                import traceback
                traceback.print_exc()
                failed.append((c,tag))
    if failed:raise RuntimeError(failed)
