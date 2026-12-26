from generate import *
assert 'A6000' in torch.cuda.get_device_name()
pipe=load_pipe(True)
pipe.unet.conditioning_scale=.75
assert pipe.scheduler.config.prediction_type=='v_prediction'
with torch.inference_mode():
    for i,(_,seed,*_) in read(Path('selected.json')).items():
        d=pre/i;ref=d/'reference.png';dep=d/'raw.png'
        if not (d/'F.json').exists():
            seed_all(seed)
            img=pipe(Image.open(ref),depth_image=Image.open(dep).convert('RGBA'),guidance_scale=CFG,num_inference_steps=36).images[0]
            img.save(d/'F.png')
            dump(d/'F.json',dict(arm='F',seed=seed,base=.75,steps=36,cfg=CFG,rgb=sha(d/'F.png'),input=sha(d/'input.png'),
                reference=sha(ref),weights=sha(d/'raw.npz'),depth=sha(dep)))
        assert sha(d/'F.png')==read(d/'F.json')['rgb']
        one(pipe,i,'D')
