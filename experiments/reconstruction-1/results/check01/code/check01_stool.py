"""Controlled single inputs. Reuse the renderer, vary viewpoint and support layout."""
from pathlib import Path
import sys, os, json
root=Path(os.environ["LAB"])/"results/pilot-v1/report/check01/new"
from check01_replay import load, go
if __name__ == '__main__':
    if '--prepare' in sys.argv:from check01_input import render,Image
    else:pipe=load(Path(os.environ['LAB'])/'checkpoints')
    for i,(n,az,seed) in enumerate([(3,0,42),(3,26,42),(3,45,42),(3,75,42),(3,35,123),(3,18,777),(3,25,2026),(3,0,123),(3,56,777),(3,49,123),(3,11,123),(3,43,2026)],37):
        d=root/('N%02d'%i);d.mkdir(parents=True,exist_ok=True)
        if '--prepare' in sys.argv:
            if (d/'input.json').exists():continue
            spec=['stool',n,az];im=render(spec);im.save(d/'input.png')
            fg=im.crop(im.getchannel('A').getbbox());side=round(max(fg.size)/.65)
            ref=Image.new('RGBA',(side,side));ref.paste(fg,((side-fg.width)//2,(side-fg.height)//2));ref.save(d/'reference.png')
            (d/'input.json').write_text(json.dumps(dict(id=d.name,shape=spec,source_only=True)))
        else:go(pipe,d,d,seed,36)
