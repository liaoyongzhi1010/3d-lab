from mv41_base import *
from suite import torch,seed_all,load_pipe
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    p=load_pipe(False)
    for c in sys.argv[1:]:
        d=D/c;info=read(d/'source.json');s=info['seed']
        ref=d/'reference.png';assert sha(ref)==info['reference_sha']
        if (d/'A.json').exists():continue
        seed_all(s)
        with torch.inference_mode():im=p(Image.open(ref),num_inference_steps=36).images[0]
        im.save(d/'A.png')
        dump(d/'A.json',dict(seed=s,steps=36,arm='A',reference=sha(ref),rgb=sha(d/'A.png')))
        print('baseline',c,flush=True)
