"""Evaluate generated foreground, calibrated common scan points and reconstructed meshes.
No metric here controls generation, scene calibration or case selection."""
import json,sys,time
import numpy as np
from PIL import Image
from conflicts import read_masks,from_rgb,audit,project
from guide31_views import heldout
from cross32 import SEED,case,IDS,SPLIT,sha,torch
from four_eval import covisible,rgb
from pipeline import encode
import mesh31

def iou(m,h):
    return (m&h).sum((1,2))/(m|h).sum((1,2))

def truth(c):
    inp,d=case(c)
    dest=d/'GT.png'
    if not dest.exists():
        mesh31.CASES[c]=SPLIT,IDS[c],[42]
        ref=mesh31.targets(c)
        Image.fromarray(ref.reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)).save(dest)
    gt=inp.parent/'gt.npz'
    with np.load(gt) as data:
        m=data['mask']
        encode(data['depth'],m).save(d/'GTdepth.png')
    info={}
    for tag in ['SI','H','G']:
        src=d/('depth_'+tag) if tag!='SI' else d
        with np.load(src/'r18/geometry.npz') as pr:
            info[tag]=iou(pr['mask'],m).tolist()
    (d/'depth_iou.json').write_text(json.dumps(info))
    return m,gt

def check(c,tags,pixels):
    _,d=case(c)
    gt,file=truth(c)
    src,dst=covisible(file)
    assert len(src)>100
    common=np.ones(len(src),dtype=bool)
    for tag in tags:
        m=read_masks(d/tag/'fusion48').ravel()
        common &= m[src]&m[dst]
    assert common.sum()>100
    result=[]
    for tag in tags:
        mesh=json.loads((d/(tag+'-mesh.json')).read_text())
        assert mesh['sha256']==sha(d/tag/'views.png')==sha(d/(tag+'.png'))
        img=rgb(d/tag)
        row=dict(case=c,name=IDS[c],arm=tag,seed=SEED,**{k:mesh[k] for k in ('fscore','precision','recall','cd','sha256')})
        row.update(common=float(common.mean()),rgb_l1=float(np.abs(img[src[common]]-img[dst[common]]).mean()))
        for label,mask in [('u2',read_masks(d/tag/'fusion48')),('bg',from_rgb(d/tag/'fusion48',20))]:
            loo=heldout(mask,pixels)
            err=audit(mask,pixels,pad=3)
            m=mask.ravel()
            den=mask.sum((1,2))
            row[label]=dict(loo=loo.tolist(),iou=iou(mask,gt).tolist(),rejected=err.sum((1,2)).tolist(),area=den.tolist(),
                            unsupported=float(err.sum()/den.sum()),conflict=float((m[src]^m[dst]).mean()),both=float((m[src]&m[dst]).mean()))
        result.append(row)
        print('EVAL',c,tag,*[round(v,4) for v in [row['fscore'],row['u2']['conflict'],row['u2']['both'],np.mean(row['u2']['loo'])]],flush=True)
    (d/('audit-'+''.join(tags)+'.json')).write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    tags=sys.argv[1:]
    assert 'A6000' in torch.cuda.get_device_name()
    if tags==['gt']:
        for c in IDS:truth(c)
    else:
        pix=project(192)
        for c in IDS:
            for _ in range(320):
                if all((case(c)[1]/(t+'-mesh.json')).exists() for t in tags):break
                time.sleep(3)
            check(c,tags,pix)
