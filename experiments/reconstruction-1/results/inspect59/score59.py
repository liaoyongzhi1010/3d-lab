from common import *
import torch,score
assert 'A6000' in torch.cuda.get_device_name()
models=score.build()
for tag in sys.argv[1:]:
    for i,n in items(tag):
        d=trial(i,n)
        for name in ['GT.png','gt-mask.png']:copy(base(i)/name,d/name)
        for a in 'AFK':
            file=d/('score_'+a+'.json')
            if not file.exists():score.score(d,a,*models)
            r=read(file)
            assert r['sha']==sha(d/(a+'.png')) and r['gt']==sha(d/'GT.png') and r['seed']==n
        print('scored',i,n,flush=True)
