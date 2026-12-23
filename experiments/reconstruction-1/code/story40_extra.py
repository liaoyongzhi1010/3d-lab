"""Complete the 3-of-6 intervention, then test the combined pipeline without any image selection."""
from story40_run import *
import itertools
def extra():
    for c in CASES[:2]:
        for views in itertools.combinations(range(1,7),3):
            if views in [(1,3,5),(2,4,6)]:continue
            yield c,'mix'+''.join(map(str,views))
def intervene():
    from depth34_eval import pack
    from den39_eval import images
    from story40_measure import score
    import den39_reconstruct as rec
    rec.F=F
    model,session=rec.mesh_assets()
    for c,key in extra():
        d=F/c
        img=images(d/'REF.png')
        changed=images(d/'all.png')
        views=list(map(int,key[3:]))
        for v in views:img[v-1]=changed[v-1]
        f=d/(key+'.png')
        Image.fromarray(pack(img)).save(f)
        write(f.with_suffix('.json'),dict(rgb=sha(f),missing_views=views,kind='diagnostic'))
        rec.render(model,session,c,key,True)
        score(c,key)
def geometry():
    import den39_project as p
    import real37_geometry as geom
    p.D=F/'combined'
    net=geom.model_tgs()
    for c in CASES:
        u=F/c;d=p.D/c;d.mkdir(parents=True,exist_ok=True)
        copy(u/'input.png',d/'input.png')
        for ext in ['npz','png']:copy(u/('cal.'+ext),d/('raw.'+ext))
        img=Image.open(d/'input.png').convert('RGBA')
        ma=geom.ft(np.asarray(img.getchannel('A'),dtype='f')/255)
        field,stats=geom.calibrate(geom.predict(net,img),ma)
        geom.project(d,'repeat',field,ma)
        with np.load(d/'repeat.npz') as a,np.load(d/'raw.npz') as b:
            diff=float((a['mask']!=b['mask']).mean())
            # Report numerical drift. Do not substitute this second field for the archived one.
        write(d/'replicate.json',dict(mask_difference=diff,source_before=stats['source_before'],source_best=stats['source_best']))
        print('CAL',c,diff,flush=True)

@torch.inference_mode()
def combined():
    from den39_run import Exchange
    from real37_generate import hook
    pipe=load_pipe(True)
    for c,s in PAIRS:
        d=F/c;cal=d
        key='E'+str(s)
        if (d/(key+'.json')).exists():continue
        # Keep the exact same projection as G, changing only D's denoising step.
        link=Exchange(cal);test=link.test()
        ref=d/'reference.png';dep=d/'cal.png'
        assert sha(dep)==read(d/'fit.json')['depth']
        with np.load(d/'cal.npz') as z:w=torch.tensor(z['weight'],device='cuda')[:,None]
        pipe.unet.conditioning_scale=1.
        trace=[]
        h=pipe.unet.controlnet.register_forward_hook(hook(w,trace))
        seed_all(s)
        prev=link.install(pipe.scheduler,.55)
        try:im=pipe(Image.open(ref),num_inference_steps=36,depth_image=Image.open(dep).convert('RGBA')).images[0]
        finally:
            h.remove();pipe.scheduler.step=prev
        assert len(trace)==len(link.trace)==36 and sum(bool(x.get('modified')) for x in link.trace)==25
        dest=d/(key+'.png');im.save(dest)
        write(dest.with_suffix('.json'),dict(arm='E',input=sha(d/'input.png'),reference=sha(ref),steps=36,depth=sha(dep),
              seed=s,scale=1.,rgb=sha(dest),links=sha(cal/'links.npz'),strength=.55,control=trace,trace=link.trace,test=test))
        print('FULL',c,key,flush=True)
def decode():
    import den39_reconstruct as rec
    from story40_measure import score
    rec.F=F
    model,session=rec.mesh_assets()
    deadline=time.time()+1700
    for c,s in PAIRS:
        key='E'+str(s);d=F/c
        while not (d/(key+'.json')).exists():
            assert time.time()<deadline
            time.sleep(8)
        rec.render(model,session,c,key,True)
        score(c,key)
def tables():
    import story40_measure as m
    tasks=list(m.jobs())+list(extra())+[(c,'E'+str(s)) for c,s in PAIRS]
    assert len(set(tasks))==len(tasks)==162
    m.jobs=lambda:iter(tasks)
    for c,k in tasks:
        d=F/c
        record=read(d/(k+'-scores.json'))['summary']
        assert record['source']==sha(d/(k+'.png'))==read(d/(k+'-border-field.json'))['source']
        if k[0]=='E':
            e=read(d/(k+'.json'));b=read(d/('D'+k[1:]+'.json'))
            assert e['control']==b['trace'] and e['seed']==b['seed'] and e['depth']==b['depth']
            assert e['links']==sha(d/'links.npz')==read(d/('G'+k[1:]+'.json'))['links']
    assert m.metrics()==162
if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    {'mix':intervene,'geometry':geometry,'full':combined,'decode':decode,'tables':tables}[sys.argv[1]]()
