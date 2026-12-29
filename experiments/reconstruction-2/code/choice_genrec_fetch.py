"""Download only public, immutable model snapshots and verify file digests."""
from pathlib import Path
import hashlib,json,subprocess,sys,os
root=Path(os.environ['R'])/'models/genrec'
def fetch(repo,commit,wanted,folder):
    folder.mkdir(parents=True,exist_ok=True)
    api='https://huggingface.co/api/models/'+repo+'/revision/'+commit+'?blobs=true'
    raw=subprocess.check_output(['curl','-fsSL','--retry','4',api])
    data=json.loads(raw)
    assert data['sha']==commit and not data['gated']
    for name in wanted:
        row=next(r for r in data['siblings'] if r['rfilename']==name)
        dst=folder/name
        tmp=dst.with_suffix('.download')
        sha=row.get('lfs',{}).get('sha256')
        print(repo,commit,name,row['size'],sha,flush=True)
        if not dst.exists():
            if not tmp.exists() or tmp.stat().st_size!=row['size']:
                subprocess.run(['curl','-fsSL','--retry','6','--retry-all-errors','--speed-limit','8192','--speed-time','45','-C','-','https://huggingface.co/'+repo+'/resolve/'+commit+'/'+name,'-o',str(tmp)],check=True)
        src=dst if dst.exists() else tmp
        assert src.stat().st_size==row['size']
        h=hashlib.sha256()
        with open(src,'rb') as f:
            for b in iter(lambda:f.read(8<<20),b''): h.update(b)
        if sha:assert h.hexdigest()==sha
        else:assert hashlib.sha1(('blob '+str(row['size'])+'\0').encode()+src.read_bytes()).hexdigest()==row['blobId']
        if src!=dst:src.rename(dst)
        print('verified',name,h.hexdigest(),flush=True)
fetch('atcelen/GenRec','d0254529338a9c690dea85c70e8b6f62a341c05e',['genrec.safetensors'],root)
fetch('depth-anything/DA3NESTED-GIANT-LARGE','8615eefb62f2db4f8d6ebaa59160086981672829',['config.json','model.safetensors'],root/'da3')
