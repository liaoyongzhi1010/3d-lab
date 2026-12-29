"""Rerender the same hashed FreeSplatter-O object PLY. No model forward pass."""
import os,sys,time,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from rig82 import align,ANGLES
from guard import unsafe
BASE=Path('../inspect77')
PILOT=['X210-42','X212-42','N04-42','X174-2718']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def ply(path,n):
    with path.open('rb') as f:
        header=[f.readline().strip().decode() for _ in range(27)]
        assert header[:3]==['ply','format binary_little_endian 1.0','element vertex '+str(n)] and header[-1]=='end_header'
        assert [s.split()[-1] for s in header[3:-1]]==['x','y','z']+['f_dc_'+str(i) for i in range(3)]+['f_rest_'+str(i) for i in range(9)]+['opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
        q=torch.from_numpy(np.fromfile(f,'<f4').reshape(n,23)).cuda()
    pc=GaussianModel(sh_degree=1,scaling_activation_type='exp')
    return pc.set_data(q[:,:3].contiguous(),q[:,3:15].reshape(-1,4,3).contiguous(),q[:,16:19].contiguous(),q[:,19:23].contiguous(),q[:,15:16].contiguous())
def draw(pc,poses,k):
    k=torch.tensor(k,device='cuda')
    cams=torch.tensor(poses,device='cuda')
    res=[render(pc,320,320,v,j) for v,j in zip(cams,k)]
    a=torch.stack([r['alpha'][0] for r in res])
    im=torch.stack([r['render'] for r in res]).permute(0,2,3,1)-.5*(1-a[...,None])
    assert torch.isfinite(a).all() and torch.isfinite(im).all()
    return {name:np.hstack(np.rint(x.cpu().numpy().clip(0,1)*255).astype('uint8')) for name,x in [('field',im),('alpha',a)]}
def run(tag,row):
    dirs={'full':Path('fields')/tag,'center':Path('center/fields')/tag}
    if all((d/'F-field.json').is_file() for d in dirs.values()):return
    src=BASE/'fields'/tag
    meta=read(src/'F-field.json')
    assert meta['angles']==[list(x) for x in ANGLES] and row['F'][1]==meta['source'] and sha(src/'F.ply')==meta['ply']
    a=np.load(src/'F-poses.npz')
    variants,e=align(a['camera'])
    assert np.max(abs(e-a['error']))<.003
    pc=ply(src/'F.ply',meta['splats'])
    ref=draw(pc,a['render'],a['intrinsic'])
    audit={}
    for key,v in ref.items():
        im=np.array(Image.open(src/('F-'+key+'.png')))
        delta=np.abs(im.astype(float)-v)
        audit[key]=dict(rmse=float(np.sqrt((delta**2).mean())),mae=float(delta.mean()),peak=float(delta.max()))
    print('replay',tag,audit,flush=True)
    assert all(t['rmse']<.5 for t in audit.values()),'replay deviation in 8-bit units'
    for name,d in dirs.items():
        d.mkdir(parents=True,exist_ok=True)
        extra=variants[name];poses=extra.pop('render')
        images=draw(pc,poses,a['intrinsic'])
        for key,v in images.items():Image.fromarray(v).save(d/('F-'+key+'.png'))
        np.savez(d/'F-poses.npz',camera=a['camera'],render=poses,intrinsic=a['intrinsic'],error=extra['errors'])
        m=dict(meta,**dict(extra,variant=name,render=sha(d/'F-field.png'),alpha=sha(d/'F-alpha.png'),replay=audit,old_error=a['error'].tolist(),
                old_scale=meta['scale'],poses_mean_error_deg=float(np.mean(extra['errors'])),input_poses=sha(src/'F-poses.npz'),script=sha(__file__),alignment=sha('rig82.py')))
        tmp=d/'F-field.tmp'
        tmp.write_text(json.dumps(m,indent=1,allow_nan=False));tmp.replace(d/'F-field.json')
    print('OK',tag,float(np.mean(e)),m['support'],flush=True)
if __name__=='__main__':
    assert sha(BASE/'plan.json')=='4497c7d5bf7a76ddcf2c4956b8ed3eb4cf5bf2846db60d1ca4980b8ef98c04b4'
    rows={r['id']+'-'+str(r['seed']):r for r in read(BASE/'plan.json')}
    keys=PILOT if '--pilot' in sys.argv else list(rows)
    while unsafe():time.sleep(1)
    import torch
    from freesplatter.models.renderer.gaussian_utils import GaussianModel,render
    while unsafe():time.sleep(1)
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.18)
    with torch.inference_mode():
        for tag in keys:
            if unsafe(os.getpid()):time.sleep(1);sys.exit(75)
            run(tag,rows[tag])
    print('DONE',len(keys),torch.cuda.max_memory_allocated())
