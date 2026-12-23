"""Test whether the fitted proxy mask improves foreground separation. No RGB editing."""
import numpy as np
import sys,shutil,json
from PIL import Image
from guide31 import paths,sha
import guide31_eval as evaluate
def mask(c,seed,source='fit'):
    suffix='' if seed==42 else str(seed)
    name=source+'mask'+suffix
    import rembg
    _,_,d=paths(c)
    p=d/name;p.mkdir(exist_ok=True)
    src=d/(source+suffix+'.png')
    shutil.copyfile(src,p/'views.png')
    shutil.copyfile(src,d/(name+'.png'))
    f=np.load(d/'fit_input/r18/geometry.npz')['mask']
    base=rembg.remove
    overlap=[]
    def corrected(im,session):
        i=len(overlap)
        t=base(im,session=session)
        alpha=np.asarray(t)[...,3]
        clean=np.minimum(alpha,255*f[i].astype('uint8'))
        overlap.append(int(((alpha>127)&~f[i]).sum()))
        t.putalpha(Image.fromarray(clean))
        return t
    try:
        rembg.remove=corrected
        evaluate.run(c,[name])
    finally:rembg.remove=base
    assert sha(src)==sha(p/'views.png')
    if overlap:
        assert len(overlap)==6
        (d/(('mask_removed' if source=='fit' else 'A_mask_removed')+suffix+'.json')).write_text(json.dumps(overlap))
if __name__=='__main__':
    assert 'A6000' in evaluate.torch.cuda.get_device_name()
    source="A" if "--baseline" in sys.argv else "fit"
    for c in sys.argv[1:]:
        if c.startswith("--"): continue
        for seed in ([42,123,2026] if c in ('W116','W118') else [42]):mask(c,seed,source)
