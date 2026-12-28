"""Fetch numbered public RealEstate10K pixelSplat test shards with LFS integrity verification."""
import hashlib,sys,json,urllib.request,subprocess
from pathlib import Path
from prepare import data
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(start,stop):
    api='https://huggingface.co/api/datasets/lhmd/re10k_torch/tree/main/test?limit=100'
    refs={i['path']:i['lfs']['oid'] for i in json.load(urllib.request.urlopen(api,timeout=25)) if 'lfs' in i}
    assert refs['test/000000.torch']==sha(data/'test0.torch')
    for i in range(start,stop):
        fn=f'test/{i:06}.torch'
        out=data/f'test{i}.torch'
        if out.exists():
            assert sha(out)==refs[fn]
            continue
        partial=data/f'detail20_{i}.part'
        for src in ['lhmd/re10k_torch','yiren-lu/re10k_pixelsplat']:
            cmd=['curl','-fsSL','--retry','2','--max-time','90','-o',str(partial),f'https://huggingface.co/datasets/{src}/resolve/main/{fn}']
            if subprocess.call(cmd)==0 and sha(partial)==refs[fn]:
                assert not out.exists()
                partial.rename(out)
                print(i,src,refs[fn],flush=True)
                break
        else:print('unavailable',i,flush=True)
if __name__=='__main__':fetch(int(sys.argv[1]),int(sys.argv[2]))
