"""Source-only prior. Archive all geometry needed to reproduce the six depth conditions."""
from mv41_base import *
import torch
import real37_geometry as g
from pipeline import ANGLES,cameras
def save(d,tag,p,mask):
    np.savez_compressed(d/('gs_'+tag+'.npz'),**{k:x.detach().cpu().numpy() for k,x in zip(['xyz','rotation','scale','opacity'],p)})
    m=g.project(d,tag,p,mask)
    with np.load(d/(tag+'.npz')) as z:
        a=z['alpha'];conf=z['confidence'];valid=z['mask']
        assert a.shape==(6,320,320) and np.isfinite(z['depth']).all()
        for k in ['alpha','confidence','weight']:
            for i,x in enumerate(z[k],1):Image.fromarray((x.clip(0,1)*255).round().astype('uint8')).save(d/f'{tag}_{k}_V{i}.png')
        im=Image.open(d/(tag+'.png'))
        for i in range(6):
            x,y=(i%2)*320,(i//2)*320
            im.crop((x,y,x+320,y+320)).save(d/f'{tag}_depth_V{i+1}.png')
    return dict(**m,n=len(p[0]),condition_sha=sha(d/(tag+'.png')),field_sha=sha(d/('gs_'+tag+'.npz')))
def run(cases):
    assert 'A6000' in torch.cuda.get_device_name()
    net=g.model_tgs()
    for c in cases:
        d=D/c
        if (d/'fit.json').exists():continue
        im=Image.open(d/'input.png').convert('RGBA')
        assert sha(d/'input.png')==read(d/'source.json')['input_sha']
        mask=g.ft(np.asarray(im.getchannel('A'),dtype='f')/255)
        p=g.predict(net,im)
        e,k=cameras()
        dump(d/'camera.json',dict(world_to_camera=e.tolist(),intrinsic=k.tolist(),angles=ANGLES,radius=2,fov=47.1,order='row-major 3x2',z='camera depth, per-view min/max encoding'))
        a=save(d,'raw',p,mask)
        q,stats=g.calibrate(p,mask)
        # Dampen the input-side warp on views whose hidden geometry cannot be observed.
        gain=max(0.,stats['source_best']-stats['source_before'])
        beta=min(.55,6*gain) if stats['accepted'] else 0.
        blended=tuple(torch.lerp(x,y,beta).contiguous() if i in [0,3] else x for i,(x,y) in enumerate(zip(p,q)))
        b=save(d,'opt',blended,mask)
        dump(d/'fit.json',dict(input=sha(d/'input.png'),raw=a,opt=b,beta=beta,calibration=stats))
        print('GS',c,len(p[0]),round(beta,4),flush=True)
if __name__=='__main__':run(sys.argv[1:] or CASES)
