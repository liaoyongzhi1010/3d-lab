import hashlib, json, subprocess, concurrent.futures
from pathlib import Path
repos = {
 'sudo-ai/zero123plus-v1.1': None, 'sudo-ai/controlnet-zp11-depth-v1': None,
 'sudo-ai/zero123plus-pipeline':['pipeline.py'],
 'szymanowiczs/splatter-image-multi-category-v1':['model_latest.pth'],
 'TencentARC/FreeSplatter':['freesplatter-object-2dgs.safetensors']}
pins = {
    "sudo-ai/zero123plus-v1.1": "36df7de980afd15f80b2e1a4e9a920d7020e2654",
    "sudo-ai/zero123plus-pipeline": "983e66d28a3637ddd8e3e2fd8165cdff32230872",
    "sudo-ai/controlnet-zp11-depth-v1": "df826762d94790ee915ef61966f311c8c0faf7e3",
    "TencentARC/FreeSplatter": "728fad7e13bad72d7a47407be523fdb571832e08",
    "szymanowiczs/splatter-image-multi-category-v1": "d71e348f5f65079e3f6d10c6650fcd4fda9f9c9a"
}

def download(item):
    url,path,sha=item
    tmp=path.with_suffix(path.suffix+'.partial')
    if not path.exists():
        subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--connect-timeout','25','-C','-','-o',str(tmp),url],check=True)
    if sha:
        h=hashlib.sha256()
        with (path if path.exists() else tmp).open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
        assert sha==h.hexdigest(),path
    if not path.exists(): tmp.replace(path)
    print('OK',path,path.stat().st_size,flush=True)
jobs=[]
for repo,select in repos.items():
    dest=Path('checkpoints')/repo.split('/')[1]
    dest.mkdir(exist_ok=True)
    meta=dest/'revision.json'
    if not meta.exists():
        data=subprocess.check_output(['curl','-fsSL','--retry','3','https://huggingface.co/api/models/'+repo+'/revision/'+pins[repo]+'?blobs=true'])
        json.loads(data)
        meta.write_bytes(data)
    info=json.loads(meta.read_bytes())
    if info['sha'] != pins[repo]: raise ValueError('Unexpected revision: '+repo)
    for file in info['siblings']:
        name=file['rfilename']
        if name not in (select or [name]) or name in ('.gitattributes','README.md','inference.py'): continue
        path=dest/name
        assert path.resolve().is_relative_to(dest.resolve())
        path.parent.mkdir(parents=True,exist_ok=True)
        jobs.append(('https://huggingface.co/'+repo+'/resolve/'+info['sha']+'/'+name,path,file.get('lfs',{}).get('sha256')))
with concurrent.futures.ThreadPoolExecutor(5) as pool: list(pool.map(download,jobs))
print('WEIGHTS_DONE')
