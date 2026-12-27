"""Rerun fixed E with new seeds. J removes the interior filter, otherwise unchanged."""
from shared import *
import gate,cv2
import shutil,sys
from gate import disk,align,foreground
def paths():
    for i in all_ids()[:3]:
        for seed in (42,123,2026):
            d=root/'extra'/f'{i}-{seed}'
            d.mkdir(parents=True,exist_ok=True)
            yield i,seed,d
def relaxed(a,m):
    _,_,w,h=cv2.boundingRect(m)
    g=(cv2.morphologyEx(a,cv2.MORPH_CLOSE,disk(max(3,round(.10*max(w,h))))) & (1-a) & m)
    _,l,st,_=cv2.connectedComponentsWithStats(g,connectivity=8)
    keep=st[:,4]>=48
    keep[0]=False
    return keep[l]
def stage(i,seed,d):
    src,meta=reference(i)
    for name in ['input.png','reference.png','raw.png']:
        if not (d/name).exists():shutil.copyfile(src/name,d/name)
        assert sha(d/name)==sha(src/name)
    meta['seed']=seed;dump(d/'source.json',meta)
    if seed==42:
        for name in ['A.png','A.json']:
            if not (d/name).exists():shutil.copyfile(src/name,d/name)
            assert sha(d/name)==sha(src/name)
def mask(d,selector):
    assert sha(d/'A.png')==read(d/'A.json')['rgb']
    cond=grid(np.array(Image.open(d/'raw.png').convert('RGBA')))
    m=(cond[:,:,:,3]>127).astype('uint8')
    a=grid(np.array(Image.open(d/'A.png').convert('RGB')))
    pair=[align(foreground(img),t) for img,t in zip(a,m)]
    masks=np.stack([p[0] for p in pair])
    reg=np.array([p[1] for p in pair])
    gaps=np.stack([selector(y,t) if s>=.7 else np.zeros_like(t,bool) for y,t,s in zip(masks,m,reg)])
    # Pool before dilation, so very fine openings still occupy a cell. One cell=8px.
    tile=gaps.reshape(6,40,8,40,8).mean((2,4))>=.125
    tile=np.stack([cv2.dilate(z.astype('uint8'),disk(2)) for z in tile])
    gate=np.array([cv2.GaussianBlur(z.astype('f'),(5,5),.85) for z in tile])
    coeff=.75*(1-gate)
    assert coeff.min()>=-1e-6 and coeff.max()<=.750001

    np.save(d/'strength.npy',coeff.astype('f'))
    dump(d/'mask.json',dict(A=sha(d/'A.png'),strength=sha(d/'strength.npy'),gaps=gaps.sum((1,2)).tolist(),mean=coeff.mean((1,2)).tolist()))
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
    if h:assert trace==[13]*36
    tmp=d/(k+'.tmp.png');im.save(tmp);tmp.replace(out)
    dump(f,dict(arm=k,id=i,seed=seed,steps=36,rgb=sha(out),input=sha(d/'input.png'),reference=sha(d/'reference.png'),
        depth=sha(d/'raw.png') if k!='A' else None,strength=sha(d/'strength.npy') if h else None))
    print(d.name,k,flush=True)
if __name__=='__main__':
    op=sys.argv[1]
    if op in ('base','test','score'):
        from suite import load_pipe
        import torch
        assert 'A6000' in torch.cuda.get_device_name()
    if op=='score':
        import score
        models=score.build()
    if op in ('base','test'):pipe=load_pipe(op=='test')
    for i,seed,d in paths():
        if op=='stage':stage(i,seed,d)
        elif op=='base':
            if seed!=42:emit(pipe,i,seed,d,'A')
        elif op=='prep':
            mask(d,relaxed if seed==42 else gate.find_gap)
        elif op=='test':
            for k in ('J' if seed==42 else 'FE'):emit(pipe,i,seed,d,k)
        elif op=='score':
            for name in ['GT.png','gt-mask.png']:
                if not (d/name).exists():shutil.copyfile(pre/i/name,d/name)
                assert sha(d/name)==sha(pre/i/name)
            for k in ('J' if seed==42 else 'AFE'):
                if not (d/('score_'+k+'.json')).exists():score.score(d,k,*models)
                assert read(d/('score_'+k+'.json'))['sha']==sha(d/(k+'.png'))
