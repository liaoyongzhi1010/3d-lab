from shared import *
import torch,time,sys
from infer46 import attach
from suite import seed_all,load_pipe
@torch.inference_mode()
def run(pipe,i,key):
    d=root/'data'/i
    s,r=reference(i)
    z=read(d/'prep.json')
    ref=s/'reference.png';depth=s/'raw.png'
    assert z['raw']==sha(depth) and z['A']==sha(s/'A.png') and z['code']==sha(root/'gate.py')
    md=dict(id=i,arm=key,reference=sha(ref),input=r['input_sha'],depth=sha(depth),seed=r['seed'],steps=36,code=sha(Path(__file__)),
         prep=sha(d/'prep.json'),device=torch.cuda.get_device_name())
    f=d/(key+'.json');p=d/(key+'.png')
    if f.exists():
        h=read(f)
        assert all(h[k]==md[k] for k in md) and h['rgb']==sha(p)
        return
    trace=[];hook=None
    if key=='E':
        assert sha(d/'strength.npy')==z['strength']
        w=torch.as_tensor(np.load(d/'strength.npy'),device='cuda')[:,None]
        pipe.unet.conditioning_scale=1.
        hook=attach(pipe,w,trace)
    else:
        assert key=='fixed'
        pipe.unet.conditioning_scale=.75
    seed_all(r['seed'])
    torch.cuda.synchronize();start=time.monotonic()
    try:
        out=pipe(Image.open(ref),depth_image=Image.open(depth).convert('RGBA'),num_inference_steps=36).images[0]
    finally:
        if hook:hook.remove()
    torch.cuda.synchronize()
    assert out.size==(640,960)
    if hook:assert trace==[13]*36
    tmp=p.with_suffix('.tmp.png');out.save(tmp);tmp.replace(p)
    diff=sha(p)!=sha(s/'F.png')
    if key=='fixed' or not sum(z['affected']) and max(z['avg'])==min(z['avg'])==.75:assert not diff,i
    dump(f,dict(**md,rgb=sha(p),seconds=time.monotonic()-start,trace=trace,diff=diff))
    print(i,key,'delta',diff,flush=True)
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    run(pipe,'X082','fixed')
    for i in all_ids():run(pipe,i,'E')
