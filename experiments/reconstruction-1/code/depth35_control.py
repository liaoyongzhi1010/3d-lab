"""Verify all 6 tiles inside Zero123++ and measure effects on paired RGB output."""
from depth34_prepare import F as X,CASES,sha
from suite import load_pipe,seed_all
from PIL import Image
import torch,sys,json,numpy as np,time
F=X.parent/'depth35'
@torch.inference_mode()
def run():
    assert 'A6000' in torch.cuda.get_device_name()
    pipe=load_pipe(True)
    convert=sys.modules[pipe.__class__.__module__].to_rgb_image
    trace={}
    def inspect(module,args,kwargs):
        cond=kwargs['controlnet_cond'] if 'controlnet_cond' in kwargs else args[3]
        if trace['calls']==0:
            trace['tensor']=list(cond.shape)
            assert cond.shape[-2:]==(960,640)
            # The model may broadcast the condition over unconditional / conditional latents.
            assert torch.equal(cond,expected.expand_as(cond))
            assert len({cond[...,j//2*320:j//2*320+320,j%2*320:j%2*320+320].contiguous().cpu().numpy().tobytes() for j in range(6)})==6
        trace['calls']+=1
    hook=pipe.unet.controlnet.register_forward_pre_hook(inspect,with_kwargs=True)
    for c in sys.argv[1:] or CASES:
        d=F/c
        ref=X/c/'reference.png'
        for key in ('tgs','si','tre'):
            png=d/(key+'.png')
            out=d/(key+'-rgb.png')
            meta=out.with_suffix('.json')
            if meta.exists() and out.exists():
                prev=json.loads(meta.read_text())
                assert prev['condition']==sha(png) and prev['ref']==sha(ref) and prev['rgb']==sha(out)
                continue
            grid=Image.open(png).convert('RGBA')
            a=np.array(grid)
            for j in range(6):
                tile=np.array(Image.open(d/'tiles'/key/f'V{j+1}.png'))
                assert np.array_equal(tile,a[j//2*320:j//2*320+320,j%2*320:j%2*320+320])
            expected=pipe.depth_transforms_multi(convert(grid)).to(device=pipe.vae.device,dtype=pipe.vae.dtype)
            trace=dict(calls=0,condition=sha(png),ref=sha(ref),seed=42,steps=36,scale=.5)
            seed_all(42)
            start=time.monotonic()
            im=pipe(Image.open(ref),depth_image=grid,num_inference_steps=36).images[0]
            assert im.size==(640,960) and trace['calls']>0
            im.save(out)
            trace.update(rgb=sha(out),seconds=time.monotonic()-start)
            meta.write_text(json.dumps(trace,indent=2))
            print(c,key,trace['tensor'],trace['calls'],round(trace['seconds'],2),flush=True)
    hook.remove()
if __name__=='__main__':run()
