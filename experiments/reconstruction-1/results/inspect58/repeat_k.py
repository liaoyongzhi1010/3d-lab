"""Keep K fixed and reuse same-seed A outputs for the three diagnostic objects."""
from shared import *
import sys,shutil
from ablate import paths,emit,stage
def prep(i,seed,d,src):
    import support
    stage(i,seed,d)
    for f in ['A.png','A.json']:
        if not (d/f).exists():shutil.copyfile(src/f,d/f)
        assert sha(src/f)==sha(d/f)
    assert read(d/'A.json')['seed']==seed and read(d/'A.json')['rgb']==sha(d/'A.png')
    # Same K projection test and gate as the 26-case run.
    m=(grid(np.array(Image.open(d/'raw.png').convert('RGBA')))[:,:,:,3]>127).astype('uint8')
    a=grid(np.array(Image.open(d/'A.png').convert('RGB')))
    pair=[support.align(support.foreground(img),t) for img,t in zip(a,m)]
    gaps=np.stack([support.relaxed(y,t) if s>=.7 else np.zeros_like(t,bool) for (y,s),t in zip(pair,m)])
    gaps=support.verify(i,gaps)
    tile=gaps.reshape(6,40,8,40,8).mean((2,4))>=.125
    tile=np.stack([support.cv2.dilate(z.astype('uint8'),support.disk(2)) for z in tile])
    gate=np.array([support.cv2.GaussianBlur(z.astype('f'),(5,5),.85) for z in tile])
    np.save(d/'strength.npy',(.75*(1-gate)).astype('f'))
    if seed==42:assert sha(d/'strength.npy')==read(root/'confirm'/i/'prep.json')['strength']
    dump(d/'mask.json',dict(A=sha(d/'A.png'),strength=sha(d/'strength.npy'),gaps=gaps.sum((1,2)).tolist(),seed=seed))
op=sys.argv[1]
if op!='prep':
    import torch
    assert 'A6000' in torch.cuda.get_device_name()
    if op=='test':
        from suite import load_pipe
        pipe=load_pipe(True)
    elif op=='score':
        import score
        models=score.build()
for i,seed,src in paths():
    d=root/'repeatK'/src.name
    d.mkdir(parents=True,exist_ok=True)
    if op=='prep':prep(i,seed,d,src)
    elif seed!=42:
        if op=='test':
            assert sha(d/'strength.npy')==read(d/'mask.json')['strength']
            emit(pipe,i,seed,d,'K')
        elif op=='score':
            for n in ['GT.png','gt-mask.png']:
                if not (d/n).exists():shutil.copyfile(pre/i/n,d/n)
                assert sha(d/n)==sha(pre/i/n)
            if not (d/'score_K.json').exists():score.score(d,'K',*models)
            assert read(d/'score_K.json')['sha']==sha(d/'K.png')
