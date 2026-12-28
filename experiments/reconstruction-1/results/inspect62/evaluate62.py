"""Score all paired images in the exploratory cohort, including the direct Gaussian reference."""
import os,sys,json,time,hashlib
from pathlib import Path
import torch
from eval46 import build,resize,tensor
from statistics import mean
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
@torch.no_grad()
def measure(folder,models):
    m,l=models
    q=read(folder/'source.json')
    log=read(folder/'robust.json')
    assert log['A']==q['sha']['A'] and log['src']==q['sha']['input']
    expected={**q['sha'],**log['outputs']}
    if (folder/'K.json').exists():expected['K']=read(folder/'K.json')['rgb']
    gt=folder/'GT.png'
    assert sha(gt)==expected['GT']
    y=tensor(gt)
    for k in ['A','F','K','prior','supported','robust']:
        if k not in expected:continue
        f=folder/(k+'.png')
        assert sha(f)==expected[k]
        out=folder/(k+'-score.json')
        if out.exists() and read(out)['sha']==sha(f):continue
        rgb=tensor(f)
        lp=l(rgb,y).flatten().tolist()
        a=resize(rgb);met=[];ov=[]
        for b in torch.stack((a,torch.roll(a,-1,0)),1).split(2):
            s,h=m(images=b,return_overlap_mask=True)
            met.extend(s.flatten().tolist());ov.extend(h.float().flatten(1).mean(1).tolist())
        assert len(lp)==len(met)==len(ov)==6 and min(ov)>0
        row=dict(id=folder.name,arm=k,sha=sha(f),gt=sha(gt),met3r=met,lpips=lp,overlap=ov)
        temp=out.with_suffix('.tmp')
        temp.write_text(json.dumps(row,indent=2)+'\n');temp.replace(out)
        print(folder.name,k,round(mean(met),4),round(mean(lp),4))
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.26)
    models=build()
    for i in sys.argv[1:]:measure(Path('cases')/i,models)
    print('SCORED62')
