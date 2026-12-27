"""One pre-specified follow-up. Constant in time, mean .75, no image edits."""
from rank_trial import Path,os,sys,ids,sha,read,np,json,copy,here,root
def prepare(i):
    from scipy.stats import rankdata
    d=root/i
    p=here/'gen'/i/'confidence.npz'
    assert sha(p)==read(p.with_name('record.json'))['result']
    with np.load(p) as q:a=q['alpha'];s=q['dispersion']
    maps=np.full_like(a,.75)
    for v in range(6):
        fg=a[v]>.5
        R=(rankdata(a[v][fg])+rankdata(-s[v][fg])-1)/(2*fg.sum())
        maps[v][fg]=.50+.50*R
    assert np.allclose(maps.mean((1,2),dtype=np.float64),.75,atol=1.e-7,rtol=0.)
    m=maps.reshape(6,40,8,40,8).mean((2,4),dtype=np.float64).astype('<f4')
    assert m.min()>=.5 and m.max()<=1
    np.save(d/'strength.npy',m)
def generate(pipe,i):
    import torch
    from infer46 import attach
    from suite import seed_all
    d=root/i
    if (d/'D.json').exists():
        assert sha(d/'D.png')==read(d/'D.json')['rgb']
        return
    r=read(d/'source.json')
    m=torch.as_tensor(np.load(d/'strength.npy'),device='cuda')[:,None]
    assert torch.allclose(m.mean((2,3)),torch.full((6,1),.75,device='cuda'),atol=1.e-6,rtol=0.)
    from PIL import Image
    ref=d/'reference.png';depth=d/'raw.png'
    seed=int(r['seed'])
    stat=dict(id=i,arm='D',seed=seed,steps=36,depth=sha(depth),reference=sha(ref),input=sha(d/'input.png'),device=torch.cuda.get_device_name(),
        script=sha(Path(__file__)),strength=sha(d/'strength.npy'),bounds=[float(m.min()),float(m.mean()),float(m.max())])
    base=read(srcfile(i))
    assert all(stat[k]==base[k] for k in ('seed','steps','input','reference','depth'))
    pipe.unet.conditioning_scale=1.
    trace=[];handle=attach(pipe,m,trace)
    seed_all(seed)
    try:
        with torch.inference_mode():
            im=pipe(Image.open(ref),depth_image=Image.open(depth).convert('RGBA'),num_inference_steps=36).images[0]
    finally:handle.remove()
    assert im.size==(640,960) and trace==[13]*36
    im.save(d/'D.png')
    (d/'D.json').write_text(json.dumps(dict(**stat,rgb=sha(d/'D.png'),trace=trace),indent=2)+'\n')
    print('Generated',i,flush=True)
def srcfile(i):return Path(os.environ['PRE'])/i/'F.json'
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='prepare':
        for i in ids:prepare(i)
    elif stage=='generate':
        import run
        assert run.D==root and 'A6000' in run.torch.cuda.get_device_name()
        pipe=run.load_pipe(True)
        pipe.set_progress_bar_config(disable=True)
        for i in ids:generate(pipe,i)
    elif stage=='score':
        import score
        assert score.D==root and 'A6000' in score.torch.cuda.get_device_name()
        models=score.build()
        for i in ids:
            d=copy(i,'GT.png gt-mask.png')
            if not (d/'score_D.json').exists():score.score(d,'D',*models)
            z=read(d/'score_D.json')
            assert z['sha']==sha(d/'D.png') and z['gt']==sha(d/'GT.png')
    else:raise ValueError(stage)
