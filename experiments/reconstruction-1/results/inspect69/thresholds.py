"""Test RGB segmentation sensitivity without changing the registered scores."""
from local_check import *
def main():
    data=[]
    output=folder/'thresholds.csv'
    done={}
    if output.is_file():
        done={(r['id'],int(r['seed']),r['arm'],int(r['threshold'])):r for r in csv.DictReader(output.open(encoding='utf-8-sig'))}
    with tempfile.TemporaryDirectory() as d:
        for threshold in [8,12,20]:
            orig=(home/'archive/inspect64/raycheck.cpp').read_text()
            assert 'max(12.,6*med(ds))' in orig
            src=Path(d)/'ray.cpp'
            src.write_text(orig.replace('max(12.,6*med(ds))',f'max({threshold}.,6*med(ds))'))
            det=Path(d)/'rc'
            sp.run(['c++','-std=c++17','-O3',str(src),'-o',str(det)],check=True)
            for t in plan:
                i=t['id']; gt=loadsplit(raw(i,t['seed'],'GT').with_name('gt-mask.png'))[...,0]>0
                for n in t['seeds']:
                    for a in 'AFOD':
                        file=raw(i,n,a)
                        if not file.is_file() or not file.with_suffix('.json').exists():continue
                        dig=sha(file)
                        r=done.get((i,n,a,threshold))
                        if r and dig==r['sha']:data.append(r);continue
                        im=loadsplit(file)
                        pred=np.frombuffer(sp.check_output([str(det)],input=im.tobytes()),'u1').reshape(6,320,320)
                        fg=pred>0
                        err3=((pred==2).sum((1,2))/np.maximum(1,fg.sum((1,2)))).mean()
                        iou=((fg & gt).sum((1,2))/(fg|gt).sum((1,2))).mean()
                        data.append(dict(id=i,seed=n,arm=a,threshold=threshold,err3=err3,iou=iou,sha=dig))
    with output.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    output.with_suffix('.tmp').replace(output)
    for h in (8,12,20):
        for a in 'AFOD':
            s=[x for x in data if x['arm']==a and int(x['threshold'])==h]
            if s:print(h,a,len(s),*[round(np.mean([float(x['err3']) for x in s if proc(x)])*100,4) for proc in (lambda x:True,lambda x:x['id']!='N24',lambda x:x['id']=='N24')])
if __name__=='__main__':main()
