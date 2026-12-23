"""Test whether the fitted proxy mask improves foreground separation. No RGB editing."""
import numpy as np
import sys,shutil,json
from PIL import Image
from guide31 import paths,sha
import guide31_eval as evaluate
def mask(c):
    import rembg
    _,_,d=paths(c)
    p=d/'fitmask';p.mkdir(exist_ok=True)
    src=d/'fit.png'
    shutil.copyfile(src,p/'views.png')
    shutil.copyfile(src,d/'fitmask.png')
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
        evaluate.run(c,['fitmask'])
    finally:rembg.remove=base
    assert sha(src)==sha(p/'views.png')
    if overlap:
        assert len(overlap)==6
        (d/'mask_removed.json').write_text(json.dumps(overlap))
if __name__=='__main__':
    for c in sys.argv[1:]:mask(c)
