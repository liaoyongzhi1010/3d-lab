"""Fetch only public, pinned official GEN3C inference checkpoints. Run in chapter4 root."""
import os,sys,hashlib,time
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
root=Path(os.environ['R'])/'models/gen3c'
repos={
 'main':('nvidia/GEN3C-Cosmos-7B','Gen3C-Cosmos-7B','9bcfdb4f3924f41376daeadf6200826c12a3bf8e'),
 'tok':('nvidia/Cosmos-Tokenize1-CV8x8x8-720p','Cosmos-Tokenize1-CV8x8x8-720p','b6af495317c76f287a4131e9299936b1533f5f9f'),
 'moge':('Ruicheng/moge-vitl','moge-vitl','ad326bfb61facd6c52b5a825bc1e34d7c97d9672')}
for key in sys.argv[1:] or repos:
    repo,out,rev=repos[key]
    info=HfApi().model_info(repo,revision=rev,files_metadata=True,token=False)
    if info.gated:raise PermissionError(repo)
    for x in sorted(info.siblings,key=lambda d:d.size):
        needed = ['encoder.jit','decoder.jit','mean_std.pt','image_mean_std.pt'] if key=='tok' else ['model.pt']
        if x.rfilename not in needed:continue
        for attempt in range(4):
            try:
                print('start',repo,x.rfilename,x.size,flush=True)
                p=Path(hf_hub_download(repo,x.rfilename,revision=rev,token=False,local_dir=root/out))
                assert p.stat().st_size==x.size
                if x.lfs:
                    h=hashlib.sha256()
                    with p.open('rb') as fp:
                        for b in iter(lambda:fp.read(8388608),b''):h.update(b)
                    if h.hexdigest()!=x.lfs.sha256:raise ValueError('checksum')
                print('verified',repo,x.rfilename,flush=True)
                break
            except Exception as e:
                print(type(e).__name__,attempt,flush=True)
                if attempt==3:raise RuntimeError(repo) from None
                time.sleep(5)
