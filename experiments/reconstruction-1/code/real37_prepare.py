"""Reproduce the photo crops in sources.csv or prepare an arbitrary individual object.
Only the single photograph and an optional whole-image rectangle are used.
"""
from real37_photos import root, data, Image, ImageOps, hashlib, json, sys
import re, csv, argparse, rembg
from pathlib import Path


def prep(key,path,session,box,info):
    assert re.fullmatch('[A-Za-z0-9_-]+',key)
    d=data/key
    if (d/'calibration.json').exists():
        assert info.get('sha_input')==hashlib.sha256((d/'input.png').read_bytes()).hexdigest(), 'Use a fresh example ID'
        return
    d.mkdir(exist_ok=True,parents=True)
    orig=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    a=dict(info,box=box)
    im=orig.crop(tuple(round(v*b) for v,b in zip(box,[orig.width/195,orig.height/130]*2)))
    small=orig.copy();small.thumbnail((990,660));small.save(d/'photo.jpg',quality=93)
    im.thumbnail((1200,1200))
    im.save(d/'crop.png')
    # Neutral intensity only for segmentation. Preserve the full-color source in the reference.
    alpha=rembg.remove(im.convert('L').convert('RGB'),session=session,only_mask=True)
    im.putalpha(alpha)
    bbox=alpha.point(lambda p:255 if p>127 else 0).getbbox()
    if not bbox:raise ValueError('empty mask')
    fg=im.crop(bbox)
    n=round(max(fg.size)/.65)
    layer=Image.new('RGBA',(n,n))
    layer.paste(fg,((n-fg.width)//2,(n-fg.height)//2))
    layer=layer.resize((640,640),Image.Resampling.LANCZOS)
    layer.save(d/'input.png')
    a.update(sha_input=hashlib.sha256((d/'input.png').read_bytes()).hexdigest(),alpha_box=bbox)
    if 'sha_input' in info:
        assert info['sha_input']==a['sha_input'], 'Check segmentation weights and preprocessing versions'
    (d/'source.json').write_text(json.dumps(a,indent=2))


def segmenter(name):
    return rembg.new_session(name,providers=['CPUExecutionProvider'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest',type=Path)
    source.add_argument('--image',type=Path)
    p.add_argument('--key')
    p.add_argument('--segmenter',default='birefnet-general-lite')
    args=p.parse_args()
    if args.image:
        assert args.key
        prep(args.key,args.image,segmenter(args.segmenter),[0,0,195,130],
             dict(name=args.image.name,sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),mask_model=args.segmenter))
    else:
        sessions={}
        for row in csv.DictReader(args.manifest.open()):
            path=root/row['archive']/row['name']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
            name=row['mask_model']
            if name not in sessions:sessions[name]=segmenter(name)
            box=list(map(int,row['crop195x130'].split()))
            prep(row['obj'],path,sessions[name],box,{k:row[k] for k in ['archive','name','sha256','url','mask_model','sha_input']})
