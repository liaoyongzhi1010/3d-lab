"""Two paired repeat seeds. Keep the entire six-view set for every run and use one backend."""
import sys,shutil
from guide31 import paths,S,record,synth,torch
cases=['W116','W118']
seeds=[123,2026]
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    arm=sys.argv[1]
    for c in cases:
        img,_,d=paths(c)
        for seed in seeds:
            lab=arm+str(seed)
            a=S(seed=seed,steps=36,arm=arm,out=d/'fit_input' if arm=='fit' else d,dest=d/lab,image=img,scale=.5,shared=False,shift=False)
            record(a,'generate',synth)
            shutil.copyfile(a.dest/'views.png',d/(lab+'.png'))
