"""Two-pass depth guidance. No ground-truth targets are loaded by either pass."""
import sys
import hashlib
import numpy as np
import torch
from PIL import Image
from repro_cases import SPLIT
from suite import jobs, record, synth, load_pipe, seed_all, cameras, encode

RES = 192


@torch.inference_mode()
def proxy(a):
    import cv2
    from conflicts import project, from_rgb, expand
    src = a.out/'A'/str(a.seed)
    assert (src/'generate.json').exists()
    rgb_masks = from_rgb(src/'fusion48')
    v, k = cameras()
    device = 'cuda'
    g = (2.*(torch.arange(RES, device=device)+.5)/RES-1.)*.9
    xyz = torch.cartesian_prod(g,g,g)
    pix = project(RES)
    ms = expand(torch.as_tensor(rgb_masks,device=device), 1)
    hits = torch.stack([torch.cat((m.ravel(),m.new_zeros(1)))[p] for m,p in zip(ms,pix)])
    # The input was rendered at azimuth/elevation 0, focal length doubled at 640px.
    mask = np.asarray(Image.open(a.image).getchannel("A")) > 127
    source = expand(torch.as_tensor(mask[None],device=device), 6)[0]
    x,y,z = xyz.T
    u = (320+2*k[0,0,0]*y/(2.-x)).floor().long()
    w = (320-2*k[0,1,1]*z/(2.-x)).floor().long()
    valid = (u>=0)&(u<640)&(w>=0)&(w<640)&source[w.clamp(0,639),u.clamp(0,639)]
    # One generated view may be an outlier. Input silhouette is always required.
    occ = valid & (hits.sum(0)>=5)
    points = xyz[occ]
    depth = []
    for i, view in enumerate(torch.as_tensor(v,device=device)):
        d = points@view[2,:3]+view[2,3]
        zbuf = d.new_full((320*320+1,),9.)
        zbuf.scatter_reduce_(0, pix[i,occ].long(), d, 'amin')
        surface = zbuf[:-1].reshape(320,320).cpu().numpy()
        surface = cv2.morphologyEx(surface,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        depth.append(cv2.medianBlur(surface,3))
    depth = np.stack(depth)
    keep = depth < 8
    np.savez_compressed(a.dest/'proxy.npz', depth=np.where(keep,depth,0),mask=keep)
    return dict(resolution=RES, occupied=len(points), foreground=keep.sum((1,2)).tolist(),
                baseline_sha256=hashlib.sha256((src/'views.png').read_bytes()).hexdigest())


@torch.inference_mode()
def guided(a):
    pipe = load_pipe(True)
    pipe.unet.conditioning_scale = a.scale
    with np.load(a.dest/'proxy.npz') as z:
        depth = encode(z['depth'], z['mask'])
    depth.save(a.dest/'condition.png')
    seed_all(a.seed)
    result = pipe(Image.open(a.out/'reference.png'), num_inference_steps=a.steps,
                  depth_image=depth).images[0]
    assert result.size == (640,960)
    result.save(a.dest/'views.png')
    return {'sha256': hashlib.sha256((a.dest/'views.png').read_bytes()).hexdigest()}


def run(stage, arm, seed=42):
    from cup_probe import reconstruct
    assert arm in ('A','weak','consensus','B')
    for a in jobs(SPLIT,[arm]):
        if a.seed != seed:
            continue
        if stage=='proxy':
            assert arm=='consensus'
            record(a,'proxy',proxy)
        elif stage=='generate':
            record(a,stage,guided if arm=='consensus' else synth)
        elif stage=='mesh':
            reconstruct(a)
        else:
            raise ValueError(stage)


if __name__=='__main__':
    run(*sys.argv[1:3], int(sys.argv[3]) if len(sys.argv)>3 else 42)
