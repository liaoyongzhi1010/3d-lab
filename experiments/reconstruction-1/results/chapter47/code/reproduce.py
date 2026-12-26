"""Replay an archived sample from its lossless depth PNG and full precision pooled confidence.
No access to other study outputs during inference. Compare hashes only after saving images."""
from mv41_base import *
from suite import load_pipe,seed_all
import run as model
import torch
root=Path(__file__).resolve().parents[1]
assert (D.resolve()!= (root/'raw').resolve()) and 'A6000' in torch.cuda.get_device_name()
ids=sys.argv[1:] or ['H05']
assert set(ids).issubset({p.stem for p in (root/'maps').glob('*.json')})
for c in ids:
    d=D/c;d.mkdir(exist_ok=True)
    for file in ['input.png','reference.png','source.json','raw.png']:
        shutil.copyfile(root/'raw'/c/file,d/file)
os.environ['ADD47']=' '.join(ids)
p=load_pipe(False)
for c in ids:
    d=D/c;info=read(d/'source.json')
    seed_all(info['seed'])
    with torch.inference_mode():im=p(Image.open(d/'reference.png'),num_inference_steps=36).images[0]
    im.save(d/'A.png')
    dump(d/'A.json',dict(seed=info['seed'],reference=info['reference_sha'],arm='A',steps=36,rgb=sha(d/'A.png')))
load_pipe.cache_clear()
del p
torch.cuda.empty_cache()
pipe=load_pipe(True)
for c in ids:
    d=D/c
    for k in 'FTP':model.generate(pipe,c,k,root/'maps'/(c+'.json'))
    for k in 'AFTP':
        a=sha(d/(k+'.png'));b=sha(root/'raw'/c/(k+'.png'))
        print(c,k,'byte_identical',a==b,a,flush=True)
