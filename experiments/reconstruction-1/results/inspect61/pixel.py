"""Simplification L. Every retained pixel needs another supporting camera. No GT during sampling."""
from common import *
from collections import Counter
def tasks():
    for b in ('counts','scans','first','repeat'):
        for i,n in items(b):yield i,n,trial(i,n),root/'pixel'/f'{i}-{n}'
def prepare():
    from ablate_source import filters
    from variants import disk,cv2
    nums=Counter()
    for i,n,t,d in tasks():
        d.mkdir(parents=True,exist_ok=True)
        gaps=filters(i,n)['one']
        tile=gaps.reshape(6,40,8,40,8).mean((2,4))>=.125
        tile=np.stack([cv2.dilate(z.astype('uint8'),disk(2)) for z in tile])
        gate=np.array([cv2.GaussianBlur(z.astype('f'),(5,5),.85) for z in tile])
        h=d/'strength.npy';np.save(h,(.75*(1-gate)).astype('f'))
        for f in ['raw.png','reference.png','input.png']:copy(base(i)/f,d/f)
        dump(d/'mask.json',dict(A=sha(t/'A.png'),strength=sha(h),seed=n,gaps=gaps.sum((1,2)).tolist()))
        method='new'
        for m,tag in [('K',''),('J','J-')]:
            if sha(h)!=sha(t/(tag+'strength.npy')):continue
            method=m
            v=read(t/(m+'.json'));assert v['seed']==n and v['rgb']==sha(t/(m+'.png'))
            copy(t/(m+'.png'),d/'L.png')
            dump(d/'L.json',dict(v,arm='L',reuse=m,strength=sha(h)))
            break
        nums[method]+=1
    print('L control matrices',nums)
def sample():
    from warm import prepare,unsafe,torch,time
    from extra import emit
    if all((d/'L.json').exists() for i,n,t,d in tasks()):return
    torch.set_num_threads(1)
    model=prepare(True)
    print('L ready')
    while unsafe():time.sleep(1.)
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    model.to('cuda')
    for i,n,t,d in tasks():
        emit(model,i,n,d,'L')
def score():
    import torch
    from eval46 import build,resize,tensor
    from statistics import mean
    assert 'A6000' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.255)
    models=None
    with torch.no_grad():
        for i,n,t,d in tasks():
            f=d/'L.png'; q=read(d/'L.json');out=d/'score_L.json'
            assert q['rgb']==sha(f) and q['seed']==n
            if out.exists():
                assert read(out)['rgb']==sha(f)
                continue
            if q.get('reuse'):
                a=read(t/('score_'+q['reuse']+'.json'))
                assert a['rgb']==q['rgb']
                dump(out,dict(a,arm='L',reuse=q['reuse']))
                continue
            if models is None:models=build()
            m,l=models;y=tensor(f)
            gt=root/'truth'/i/'GT.png'
            lp=l(y,tensor(gt)).flatten().tolist() if gt.exists() else [None]*6
            z=resize(y);ms=[];ov=[]
            for b in torch.stack((z,torch.roll(z,-1,0)),1).split(2):
                s,h=m(images=b,return_overlap_mask=True)
                ms.extend(s.flatten().tolist());ov.extend(h.float().flatten(1).mean(1).tolist())
            assert len(ms)==len(lp)==len(ov)==6 and min(ov)>0
            views=[dict(v=j+1,met3r=ms[j],lpips=lp[j],overlap=ov[j]) for j in range(6)]
            avg=dict(met3r=mean(ms),lpips=mean(lp) if gt.exists() else None,overlap=mean(ov))
            dump(out,dict(arm='L',id=i,seed=n,rgb=sha(f),gt=sha(gt) if gt.exists() else None,views=views,avg=avg))
            print(i,n,'L',avg)
if __name__=='__main__':
    {'prepare':prepare,'sample':sample,'score':score}[sys.argv[1]]()
