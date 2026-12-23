"""Fetch a small prefix of named YCB Berkeley photo archives. Read RGB pixels only."""
import os,sys,requests,tarfile,io,json,hashlib,concurrent.futures as cf
from pathlib import Path
from PIL import Image,ImageOps
root=Path(os.environ['LAB'])/'datasets/real37'
data=Path(os.environ['LAB'])/'results/pilot-v1/report/real37'
catalog='https://ycb-benchmarks.s3.amazonaws.com/data/'
def get(obj):
    folder=root/obj;folder.mkdir(exist_ok=True,parents=True)
    url=catalog+'berkeley/'+obj+'/'+obj+'_berkeley_rgb_highres.tgz'
    out=[]
    try:
        with requests.get(url,timeout=45,stream=True,headers={'Range':'bytes=0-16777215'}) as r:
            r.raise_for_status()
            with tarfile.open(fileobj=r.raw,mode='r|gz') as f:
                for m in f:
                    name=Path(m.name).name
                    if not m.isfile() or not name.lower().endswith('.jpg') or m.size>15_000_000:continue
                    buf=f.extractfile(m).read()
                    im=ImageOps.exif_transpose(Image.open(io.BytesIO(buf))).convert('RGB')
                    (folder/name).write_bytes(buf)
                    out.append(dict(name=name,url=url,size=list(im.size),sha256=hashlib.sha256(buf).hexdigest()))
                    if len(out)>=5:break
    except Exception as e:
        if not out:print(obj,str(e)[:90],flush=True)
    (folder/'manifest.json').write_text(json.dumps(out,indent=2))
    print(obj,[v['name'] for v in out],flush=True)
    return out
if __name__=='__main__':
    names=sys.argv[1:]
    allowed=set(requests.get(catalog+'objects.json',timeout=30).json()['objects'])
    assert all(n in allowed for n in names)
    with cf.ThreadPoolExecutor(4) as pool:list(pool.map(get,names))
