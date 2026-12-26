"""One frozen generation per changed six-tile depth condition. Validate identities before reuse."""
from mv41_base import *
import torch
from suite import seed_all,load_pipe
root=Path(os.environ['PRE']);out=Path(os.environ['OUT'])
assert 'A6000' in torch.cuda.get_device_name()
def synth(pipe,i,key):
    src=root/i;d=out/i
    ref=src/'reference.png';data=read(src/'F.json')
    dep=d/(key+'_d.png');md=read(d/(key+'_d.json'))
    assert data['reference']==sha(ref) and data['input']==sha(src/'input.png')==md['input']
    assert md['sha']==sha(dep) and data['arm']=='F' and (data.get('base')==.75 or data.get('amp')==[0.,0.,0.]) and data['steps']==36
    sh=sha(dep);same=sh==data['depth']
    dest=d/(key+'.png')
    if (d/(key+'.json')).exists():
        r=read(d/(key+'.json'))
        assert r['rgb']==sha(dest) and r['depth']==sh
        return
    if same:shutil.copyfile(src/'F.png',dest)
    else:
        seed_all(data['seed'])
        with torch.inference_mode():
            im=pipe(Image.open(ref),depth_image=Image.open(dep).convert('RGBA'),num_inference_steps=36).images[0]
        im.save(dest)
    dump(d/(key+'.json'),dict(arm=key,seed=data['seed'],steps=36,rgb=sha(dest),depth=sh,repeat=same,base=.75,reference=sha(ref),input=data['input']))
    print(i,key,'same' if same else 'new',flush=True)
if __name__=='__main__':
    pipe=load_pipe(True)
    pipe.unet.conditioning_scale=.75
    for i in sys.argv[2:]:
        for key in sys.argv[1]:synth(pipe,i,key)
