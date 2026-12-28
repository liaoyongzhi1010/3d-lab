"""Fresh runs use an isolated sibling directory with frozen input files only."""
import sys,os,shutil,csv,json
from pathlib import Path
import common
src=common.root
dest=Path(os.environ['REPLAY'])
assert dest.resolve().parent==src.parent and dest.name.startswith('run61-') and (dest/'targets.json').is_file()
jobs=json.loads((dest/'targets.json').read_text())
common.root=dest
from common import *
mode=sys.argv[1]
if mode=='inputs':
    for i,n in jobs:
        folder=base(i);folder.mkdir(exist_ok=True,parents=True)
        for f in ['input.png','reference.png','raw.png','raw.npz','depth.json','source.json']:
            copy(src/'data'/i/f,folder/f)
        assert sha(folder/'raw.npz')==read(folder/'depth.json')['archive']
        stage(i,n)
elif mode=='mask':
    from variants import prep
    for i,n in jobs:
        d=trial(i,n)
        for check in [False,True]:prep(i,n,d,check)
elif mode in ['A','FKJ']:
    from extra import emit,load_pipe
    import torch
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    pipe=load_pipe(mode!='A')
    for i,n in jobs:
        for k in mode:emit(pipe,i,n,trial(i,n),k)
elif mode=='score':
    from evaluate import build,process
    models=build()
    for i,n in jobs:
        gt=src/'truth'/i/'GT.png'
        if gt.exists():
            q=root/'truth'/i;q.mkdir(parents=True,exist_ok=True);copy(gt,q/'GT.png')
        process(i,n,*models)
elif mode=='compare':
    for i,n in jobs:
        d=trial(i,n)
        for k in 'AFJK':
            rgb=sha(d/(k+'.png'))
            assert rgb==read(d/(k+'.json'))['rgb']
            prior=read(src/'runs'/d.name/(k+'.json'))['rgb']
            print(d.name,k,'match' if rgb==prior else 'DIFF',rgb)
else:raise ValueError(mode)
