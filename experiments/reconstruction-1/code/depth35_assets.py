"""Download pinned Microsoft TRELLIS Gaussian path only. No mesh or radiance field weights."""
import requests,hashlib,sys,json,os,concurrent.futures as cf
from pathlib import Path
lab=Path(os.environ['LAB']);root=lab/'checkpoints/TRELLIS-image-large'
root.mkdir(parents=True,exist_ok=True)
repo='microsoft/TRELLIS-image-large'
rev='25e0d31ffbebe4b5a97464dd851910efc3002d96'
meta=requests.get('https://huggingface.co/api/models/'+repo+'/revision/'+rev+'?blobs=true',timeout=40).json()
index={e['rfilename']:e for e in meta['siblings']}
def getfile(n):
    file=root/n;file.parent.mkdir(parents=True,exist_ok=True)
    if file.exists():return
    response=requests.get('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+n,stream=True,timeout=120)
    response.raise_for_status();h=hashlib.sha256()
    tmp=Path(str(file)+'.part')
    with tmp.open('wb') as f:
        for b in response.iter_content(1<<20):f.write(b);h.update(b)
    assert tmp.stat().st_size==index[n]['size']
    if 'lfs' in index[n]:assert h.hexdigest()==index[n]['lfs']['sha256']
    tmp.replace(file);print(n,h.hexdigest(),flush=True)
getfile('pipeline.json')
cfg=json.loads((root/'pipeline.json').read_text());args=cfg['args'];print(args['models'],args.get('image_cond_model'),flush=True)
names=[p+e for k,p in args['models'].items() if k in ['sparse_structure_flow_model','sparse_structure_decoder','slat_flow_model','slat_decoder_gs'] for e in ['.json','.safetensors']]
assert len(names)==8
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(getfile,names))
