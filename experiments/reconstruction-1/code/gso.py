"""Pin an object-level pilot split. Save only original GSO assets, never rendered evaluation targets here."""
import csv
import hashlib
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(os.environ['LAB'])/'datasets/gso'
root.mkdir(parents=True,exist_ok=True)
rev = 'ee2e4626a191aaea219749b67ff50b07878a9ff3'
base = 'https://huggingface.co/datasets/hugging-3d/gso-objects/resolve/'+rev
manifest = root/'split.csv'


def get(url, dest):
    if not dest.exists():
        temp = dest.with_suffix(dest.suffix+'.partial')
        subprocess.run(['curl','-fsSL','--connect-timeout','20','--retry','4','--retry-all-errors',
                        '-o',str(temp),url],check=True)
        temp.replace(dest)


def fetch(item):
    split, name = item
    path = root/name
    path.mkdir(exist_ok=True)
    hashes = {}
    for file in ['metadata.json','model.mtl','model.obj','texture.png']:
        get(f'{base}/objects/{name}/{file}', path/file)
        hashes[file]=hashlib.sha256((path/file).read_bytes()).hexdigest()
    meta=json.loads((path/'metadata.json').read_text())
    assert meta['object_id']==name and meta['license_id']=='cc-by-4.0'
    assert b'\nf ' in (path/'model.obj').read_bytes()
    assert (path/'texture.png').read_bytes().startswith(b'\x89PNG')
    print('OK',split,name,flush=True)
    return hashes


if __name__ == '__main__':
    get('https://huggingface.co/api/datasets/hugging-3d/gso-objects/revision/'+rev,root/'catalog.json')
    catalog=json.loads((root/'catalog.json').read_text())
    assert catalog['sha']==rev
    names=sorted(i['rfilename'].split('/')[1] for i in catalog['siblings'] if i['rfilename'].endswith('/model.obj'))
    assert len(names)==1030 and all(Path(n).name==n and n not in ('.','..') for n in names)
    mugs=['Cole_Hardware_Mug_Classic_Blue','Room_Essentials_Mug_White_Yellow']
    pool=random.Random(42).sample([n for n in names if n not in mugs],22)
    items=[('validation',mugs[0])]+[('validation',n) for n in pool[:5]]
    items += [('evaluation',mugs[1])]+[('evaluation',n) for n in pool[5:]]
    assert len(set(n for _,n in items)) == 24
    with ThreadPoolExecutor(4) as pool:
        hashes=list(pool.map(fetch,items))
    with manifest.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['split','object_id','obj_sha256','texture_sha256'])
        for (split,n),h in zip(items,hashes):
            w.writerow([split,n,h['model.obj'],h['texture.png']])
    (root/'hashes.json').write_text(json.dumps(dict(zip([n for _,n in items],hashes)),indent=2))
    print('GSO_DONE')
