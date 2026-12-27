from shared import *
import shutil,score
import torch
assert 'A6000' in torch.cuda.get_device_name()
models=score.build()
for i in all_ids():
    s,r=reference(i)
    d=root/'confirm'/i
    # Evaluation-only data, in a separate directory.
    e=root/'scoreK'/i;e.mkdir(parents=True,exist_ok=True)
    for k in ['GT.png','gt-mask.png','reference.png','input.png','source.json']:
        if not (e/k).exists():shutil.copyfile(s/k,e/k)
        assert sha(e/k)==sha(s/k)
    for key in ['K']:
        for ext in ['.json','.png']:
            if not (e/(key+ext)).exists():shutil.copyfile(d/(key+ext),e/(key+ext))
            assert sha(e/(key+ext))==sha(d/(key+ext))
        p=e/('score_'+key+'.json')
        if not p.exists():score.score(e,key,*models)
        assert sha(d/(key+'.png'))==read(p)['sha']
        assert sha(s/'GT.png')==read(p)['gt']
