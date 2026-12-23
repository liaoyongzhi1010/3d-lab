"""Revisit the two documented failures with the original reference framing and seed."""
from den39_plan import *
from suite import ROOT
import torch,numpy as np
F=ROOT/'report/den39-cases'
OBJECTS=['W116','W118']
def setup():
    import real37_geometry as geom
    import den39_project as pr
    pr.D=F
    net=geom.model_tgs()
    for c in OBJECTS:
        d=F/c;d.mkdir(parents=True,exist_ok=True)
        prev=ROOT/'report/visible31'/(c+'-42')
        obj=ROOT/'visible31'/c[1:]
        hashes=read(prev/'data.json')['hashes']
        for src,dest in [('input.png','input.png'),('A.png','A42.png')]:
            assert sha(prev/src)==hashes[src]
            if not (d/dest).exists():shutil.copyfile(prev/src,d/dest)
            assert sha(d/dest)==hashes[src]
        assert sha(obj/'A/42/views.png')==sha(d/'A42.png')
        if not (d/'reference.png').exists():shutil.copyfile(obj/'reference.png',d/'reference.png')
        assert sha(d/'reference.png')==sha(obj/'reference.png')
        im=Image.open(d/'input.png').convert('RGBA')
        fg=im.crop(im.getchannel('A').getbbox())
        n=round(max(fg.size)/.65)
        ref=Image.new('RGBA',(n,n))
        ref.paste(fg,((n-fg.width)//2,(n-fg.height)//2))
        assert np.array_equal(np.array(ref),np.array(Image.open(d/'reference.png')))
        if not (d/'links.json').exists():
            mask=geom.ft(np.asarray(im.getchannel('A'),dtype='f')/255)
            geom.project(d,'raw',geom.predict(net,im),mask)
        pr.make(net,c)
        (d/'A42.json').write_text(json.dumps(dict(arm='A',seed=42,steps=36,
            input=sha(d/'input.png'),reference=sha(d/'reference.png'),rgb=sha(d/'A42.png')),indent=2))
        print('MATCH',c,n,sha(d/'A42.png'),flush=True)

@torch.inference_mode()
def generate():
    from den39_run import load_pipe,run,Exchange,seed_all
    pipe=load_pipe(True)
    for c in OBJECTS:
        d=F/c;ref=d/'reference.png'
        if not (d/'B42.json').exists():
            seed_all(42);pipe.unet.conditioning_scale=.5
            x=pipe(Image.open(ref),depth_image=Image.open(d/'raw.png').convert('RGBA'),num_inference_steps=36).images[0]
            x.save(d/'B42.png')
            (d/'B42.json').write_text(json.dumps(dict(arm='B',seed=42,steps=36,scale=.5,
                input=sha(d/'input.png'),reference=sha(ref),depth=sha(d/'raw.png'),rgb=sha(d/'B42.png')),indent=2))
            print('FIXED',c,flush=True)
        run(pipe,Exchange(d),d,42,reference=ref)
        arms=[read(d/(k+'42.json')) for k in 'ABG']
        for key in ['input','reference','seed','steps']:assert len({item[key] for item in arms})==1
        assert arms[1]['depth']==arms[2]['depth']==sha(d/'raw.png')
        assert arms[1]['scale']==arms[2]['scale']==.5 and arms[2]['active']==25
        for k in arms:assert k['rgb']==sha(d/(k['arm']+'42.png'))
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    {'setup':setup,'generate':generate}[sys.argv[1]]()
