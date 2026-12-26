"""Validate the stored sparse opacity patches, rerender and compare against aligned GT after inference."""
from mv41_base import *
from real37_geometry import ft,cameras,raster
from pipeline import encode
import torch
src=Path(os.environ['PRE']);out=Path(os.environ['OUT'])
@torch.inference_mode()
def check(c):
    r=src/c;info=read(r/'source.json')
    ids={'X080':'W116','X082':'W118','X106':'W98'}
    if c in ids:truth=src.parent.parent/'depth35'/ids[c]/'gt.npz'
    elif (r/'truth.npz').exists():truth=r/'truth.npz'
    elif (Path(os.environ['PREV'])/c/'truth.npz').exists():truth=Path(os.environ['PREV'])/c/'truth.npz'
    else:truth=LAB/'datasets/pilot-v1'/info['split']/info['object']/'gt.npz'
    with np.load(truth) as z:t=z['mask'].astype(bool);gt=z['depth'].astype('f')
    assert np.array_equal(t,grid(r/'gt-mask.png')[...,0]>0)
    path=r if (r/'raw.npz').exists() else Path(os.environ['OLD'])/c
    with np.load(path/'raw.npz') as z:raw=z['depth']

    e,k=map(ft,cameras())
    with np.load(path/'gs_raw.npz') as gs:
        x,q,s,o=tuple(ft(gs[t]).contiguous() for t in ('xyz','rotation','scale','opacity'))
    xyz={}
    for key in 'FOR':
        h=o.clone()
        if key!='F':
            md=read(out/c/(key+'_d.json'))
            patch=out/c/(key+'_opacity.npz')
            assert md['field']==sha(path/'gs_raw.npz') and sha(patch)==md['patch']
            with np.load(patch) as p:
                idx=torch.as_tensor(p['index'],device='cuda',dtype=torch.long)
                assert len(idx)==md['affected'] and len(idx)==len(torch.unique(idx))
                h[idx]=ft(p['opacity'])
        z,b=raster((x,q,s,h),e,k,320)
        m=(b>.5).cpu().numpy()
        dep=z.cpu().numpy()
        xyz[key]=dep,m
        png=r/'raw.png' if key=='F' else out/c/(key+'_d.png')
        restored=np.array(encode(dep,m),dtype=np.int16)
        stored=np.array(Image.open(png).convert('RGBA'),dtype=np.int16)
        diff=abs(restored-stored)
        assert diff[...,3].max()==0 and diff.max()<=1,(c,key,diff.max())
        if key=='F':assert abs(raw[m]-dep[m]).mean()<1.e-4
    valid=t&xyz['F'][1]&xyz['O'][1]&xyz['R'][1]
    assert valid.any((1,2)).all()
    for key,(z,m) in xyz.items():
        vals=[]
        for j in range(6):
            err=z[j][valid[j]]-gt[j][valid[j]]
            vals.append((abs(err).mean(),np.mean(err*err),(t[j]&m[j]).sum()/(t[j]|m[j]).sum(),(valid[j].sum()/t[j].sum())))
        a,b,u,v=np.mean(vals,0)
        yield dict(id=c,arm=key,mae=a,rmse=np.sqrt(b),iou=u,common_coverage=v,gt=sha(truth))
rows=[]
for c in sys.argv[1:]:
    rows.extend(check(c))
with open(out/'geometry.csv','w') as h:
    wr=csv.DictWriter(h,rows[0],lineterminator='\n');wr.writeheader();wr.writerows(rows)
print('Validated',len(rows),'GS renders.')
