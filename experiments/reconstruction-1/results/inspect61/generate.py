from common import *
import torch
from suite import load_pipe
def emit(pipe,i,seed,d,k):
    import torch
    from infer46 import attach
    from suite import seed_all
    f=d/(k+'.json');out=d/(k+'.png')
    if f.exists():
        assert read(f)['rgb']==sha(out)
        return
    h=None;trace=[]
    kwargs={}
    if k!='A':
        kwargs['depth_image']=Image.open(d/'raw.png').convert('RGBA')
        if k=='F':pipe.unet.conditioning_scale=.75
        else:
            pipe.unet.conditioning_scale=1.
            w=torch.as_tensor(np.load(d/'strength.npy'),device='cuda')[:,None]
            h=attach(pipe,w,trace)
    seed_all(seed)
    try:
        with torch.inference_mode():
            im=pipe(Image.open(d/'reference.png'),num_inference_steps=36,**kwargs).images[0]
    finally:
        if h:h.remove()
    if h:assert trace==[13]*36 and sha(d/'strength.npy')==read(d/'mask.json')['strength']
    tmp=d/(k+'.tmp.png');im.save(tmp);tmp.replace(out)
    dump(f,dict(device=torch.cuda.get_device_name(),trace=trace,arm=k,id=i,seed=seed,steps=36,rgb=sha(out),input=sha(d/'input.png'),reference=sha(d/'reference.png'),
        depth=sha(d/'raw.png') if k!='A' else None,strength=sha(d/'strength.npy') if h else None))
    print(d.name,k,flush=True)

if __name__=='__main__':
    batch,arms=sys.argv[1:]
    assert arms in ('A','F','K','FK') and 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    pipe=load_pipe(arms!='A')
    pipe.set_progress_bar_config(disable=True)
    for i,n in items(batch):
        d=stage(i,n)
        for k in arms:emit(pipe,i,n,d,k)
    print('peak MB',torch.cuda.max_memory_reserved()/1024**2,flush=True)
    print('DONE',batch,arms,flush=True)
