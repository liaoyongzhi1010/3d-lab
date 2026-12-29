"""Two pretrained alternatives. Geometry comes only from the input image at the known camera."""
from pathlib import Path
import json,hashlib,sys,time,shutil
import torch
import depth35_core as g
root=Path(__file__).resolve().parent
g.X=root/'prior';g.F=g.X
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plan():
    for item in json.loads((root/'plan.json').read_text()):
        i=item['id'];src=root.parent/'inspect65/bases'/i;d=g.where(i)
        assert sha(src/'reference.png')==item['reference']
        for n in ('input.png','reference.png'):
            if not (d/n).exists():shutil.copyfile(src/n,d/n)
            assert sha(d/n)==sha(src/n)
        yield i
def main():
    assert torch.cuda.is_available() and 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.53)
    variant=sys.argv[1];todo=[i for i in plan() if not (g.where(i)/(variant+'.json')).exists()]
    if not todo:return
    if variant=='si':
        import depth34_prepare as p,depth34_refine as z
        p.F=g.X
        for i in todo:
            p.predict_one(i);f=z.transform(g.where(i))
            g.project(i,'si',f,dict(calibrated=True,seed=42,method='Splatter Image multi-category v1'))
    else:
        assert variant=='tre'
        import tre84 as t,depth35_align as a
        g.seed_all(42);m=t.build()
        for i in todo:
            t.run(i,m);a.run(i)
if __name__=='__main__':main()
