"""Localized denoising in Zero123++ with the original per-step latent trace."""
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from repair_cases import cases,record
from suite import load_pipe,encode,seed_all
from four_way import verify


@torch.inference_mode()
def sample(a):
    pipe=load_pipe(True)
    pipe.unet.conditioning_scale=a.scale
    folder=a.out/'repairG'/str(a.seed)
    with np.load(folder/'proxy.npz') as data:
        control=encode(data['depth'],data['mask'])
    control.save(a.dest/'condition.png')
    scheduler=pipe.scheduler
    step_fn=scheduler.step
    calls=0
    if a.arm=='repairL':
        trajectory=np.load(a.out/'A'/str(a.seed)/'trajectory-v1.npy')
        with np.load(folder/'regions.npz') as data:
            w=data['weight'].reshape(3,2,320,320).transpose(0,2,1,3).reshape(960,640)
        w=torch.as_tensor(w,device='cuda')[None,None]
        gate=F.interpolate(w,trajectory.shape[-2:],mode='area')
        trace=torch.from_numpy(trajectory).to('cuda')
        def step(*args,**kwargs):
            nonlocal calls
            result=step_fn(*args,**kwargs)
            predicted=result[0]
            src=trace[calls].to(predicted)
            assert predicted.shape==src.shape
            # The depth condition acts only where reliable cross-view evidence
            # permits change. No RGB pixels or ground truth are composited.
            blended=torch.lerp(src,predicted,gate.to(predicted))
            calls+=1
            if isinstance(result,tuple):
                return (blended,*result[1:])
            result.prev_sample=blended
            return result
        scheduler.step=step
    try:
        seed_all(a.seed)
        img=pipe(Image.open(a.out/'reference.png'),num_inference_steps=a.steps,depth_image=control).images[0]
        assert img.size==(640,960)
        if a.arm=='repairL':
            assert calls==a.steps
        img.save(a.dest/'views.png')
    finally:
        scheduler.step=step_fn
    return dict(sha256=hashlib.sha256((a.dest/'views.png').read_bytes()).hexdigest(),gated_steps=calls)


if __name__=='__main__':
    for i,a in cases(['repairG','repairL']):
        src=a.out/'repairG'/str(a.seed)
        for _ in range(200):
            if (src/'detect.json').exists() and (a.out/'A'/str(a.seed)/'trajectory-v1.npy').exists():
                break
            time.sleep(2)
        record(a,'generate',sample)
        verify(a)
