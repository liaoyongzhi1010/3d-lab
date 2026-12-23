"""Four paired comparisons. The independent and fused arms consume identical raw maps."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
from PIL import Image
from suite import jobs, record, ROOT, CKPT, SEEDS

NAMES = ['Room_Essentials_Mug_White_Yellow', 'TURBOPROP_AIRPLANE_WITH_PILOT',
         'Melissa_Doug_Cart_Turtle_Block', 'BEDROOM_CLASSIC']
ARMS = ['A', 'perview1', 'fused1', 'C']
REPORT = ROOT/'report/four-way'
REPORT.mkdir(parents=True, exist_ok=True)


def runs(arms):
    plan = {(a.out.name,a.seed,a.arm):a for a in jobs('evaluation',arms) if a.out.name in NAMES}
    for s in SEEDS:
        for name in NAMES:
            for arm in arms:
                a=plan[name,s,arm]
                assert a.steps==36 and a.scale==.5
                yield a


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(a):
    meta = json.loads((a.dest/'generate.json').read_text())
    opts = meta['options']
    assert (opts['seed'],opts['arm'],opts['steps'])==(a.seed,a.arm,36)
    if a.arm!='A':
        assert opts['scale']==.5
    assert digest(a.image)==meta['input_sha256']
    assert digest(a.dest/'views.png')==meta['sha256']
    assert Image.open(a.dest/'views.png').size==(640,960)
    return meta['sha256']


@lru_cache(None)
def predictor():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    path = CKPT/'depth-anything-v2-small-hf'
    return (AutoImageProcessor.from_pretrained(path, local_files_only=True),
            AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True,
                                                       use_safetensors=True).eval().cuda())


@torch.inference_mode()
def estimate(a):
    from conflicts import read_masks
    src = a.out/'A'/str(a.seed)
    rgb = Image.open(src/'views.png').convert('RGB')
    mask = read_masks(src/'fusion48')
    proc, model = predictor()
    raw=[]
    for i in range(6):
        x,y = i%2*320,i//2*320
        image = rgb.crop((x,y,x+320,y+320))
        values = proc(images=image,return_tensors='pt')['pixel_values'].cuda()
        disp = model(pixel_values=values).predicted_depth
        disp = torch.nn.functional.interpolate(disp[:,None],size=(320,320),
                 mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        lo,hi = np.quantile(disp[mask[i]], [.01,.99])
        assert np.isfinite(lo+hi) and hi>lo
        raw.append(np.clip((hi-disp)/(hi-lo),0,1))
    d = np.stack(raw).astype('f')
    np.savez_compressed(a.dest/'proxy.npz',depth=d,mask=mask)
    return dict(baseline=digest(src/'views.png'), model='depth-anything-v2-small-hf',
                foreground=mask.sum((1,2)).tolist())


def run(stage):
    if stage=='estimate':
        for a in runs(['A','C','B']):
            verify(a)
        print('Verified 36 controls including original Gaussian B',flush=True)
        for a in runs(['perview1']):
            record(a,'estimate',estimate)
    elif stage=='fuse':
        from four_fuse import fuse
        for a in runs(['fused1']):
            record(a,'fuse',fuse)
    elif stage=='surface':
        from four_surface import surfaces
        for a in runs(['fused2']):
            record(a,'surface',surfaces)
    elif stage in ('generate','mesh','generate2','mesh2'):
        arms = ['fused2'] if stage.endswith('2') else ['perview1','fused1']
        stage=stage.rstrip('2')
        from repro_run import guided
        from cup_probe import reconstruct
        import time
        for a in runs(arms):
            needed = 'proxy.npz' if stage=='generate' else 'generate.json'
            for _ in range(100):
                if (a.dest/needed).exists():
                    break
                time.sleep(2)
            assert (a.dest/needed).exists(), a.dest
            if stage=='generate':
                record(a,'generate',guided)
                verify(a)
            else:
                verify(a)
                reconstruct(a)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    run(sys.argv[1])
