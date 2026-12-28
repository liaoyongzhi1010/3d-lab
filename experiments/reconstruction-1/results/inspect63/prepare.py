from pathlib import Path
import json,hashlib,os
import numpy as np
from PIL import Image
CASES=['X106-42','N24-42','X082-42','X215-123','X230-0','X124-42']
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def jobs():
    for c in CASES:
        for a in os.environ.get('ARMS63','AF'):
            yield c,a,Path('../inspect61/runs')/c/(a+'.png'),Path('fields')/c
if __name__=='__main__':
    import rembg
    from freesplatter.models.renderer.gaussian_utils import GaussianModel
    import diff_gaussian_rasterization as gr
    print(gr.__file__,gr.GaussianRasterizationSettings._fields)
    session=rembg.new_session('u2net',providers=['CPUExecutionProvider'])
    known={}
    for c,a,f,d in jobs():
        d.mkdir(exist_ok=True,parents=True)
        raw=Image.open(f).convert('RGB')
        assert raw.size==(640,960)
        hash=sha(f)
        name=d/(a+'-masks.png')
        if hash in known:name.write_bytes(known[hash].read_bytes())
        else:
            masks=[]
            for i in range(6):
                x,y=(i%2)*320,(i//2)*320
                rgba=rembg.remove(raw.crop((x,y,x+320,y+320)),session=session)
                masks.append(np.array(rgba.getchannel('A')))
            Image.fromarray(np.hstack(masks)).save(name)
            known[hash]=name
        (d/(a+'-input.json')).write_text(json.dumps(dict(source=hash,mask=sha(name))))
        print(c,a,flush=True)
    print('MASK_READY')
