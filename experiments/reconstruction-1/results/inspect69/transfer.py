"""Trace errors over the same pixels as inspect68. Majority vote is only for evaluation."""
import csv,subprocess as sp,tempfile
from statistics import fmean
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
from panels import raw,home,plan
from local_check import sha,loadsplit
from stats69 import write,read

def split_alpha(path):
    with Image.open(path) as p:
        return np.asarray(p.convert('RGBA').getchannel('A')).reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,320,320)>127

def grow(x):
    return np.stack([np.asarray(Image.fromarray(z.astype('uint8')).filter(ImageFilter.MaxFilter(7))) for z in x])>0

def run():
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        binary=d+'/support'
        cpp=(home/'archive/inspect64/raycheck.cpp').read_text()
        # Only use the established foreground segmentation. Skip ray tracing.
        assert '  segment(j);' in cpp
        src=Path(d)/'mask.cpp'
        src.write_text(cpp.partition(' Vec X[6]')[0]+"""
 for(int j=0;j<6;j++)segment(j);
 return fwrite(mask,1,sizeof(mask),stdout)==sizeof(mask)?0:1;
}
""")
        assert ' Vec X[6]' in cpp
        sp.run(['c++','-std=c++17','-O3',str(src),'-o',binary],check=True)
        for t in plan:
            i=t['id']; n=t['seed']
            f=split_alpha(raw(i,n,'tgs'))
            g=split_alpha(raw(i,n,'od'))
            assert np.array_equal(split_alpha(raw(i,n,'dd')),f)
            assert np.array_equal(loadsplit(raw(i,n,'GT').with_name('gt-mask.png'))[...,0]>0,g)
            regions={'extra':f&~grow(g),'missing':g&~grow(f)}
            m=read(home/'conditions'/i/'meta.json')
            row=dict(id=i,label=t['label'],tgs_iou=int((f&g).sum())/int((f|g).sum()),clip=m['clipped']/m['common'],
                     extra_pixels=int(regions['extra'].sum()),missing_pixels=int(regions['missing'].sum()))
            for a in 'AFDO':
                files=[raw(i,s,a) for s in t['seeds']]
                if not all(p.is_file() and p.with_suffix('.json').is_file() for p in files):continue
                masks=[]
                for p in files:
                    assert sha(p)==read(p.with_suffix('.json'))['rgb']
                    pred=np.frombuffer(sp.check_output([binary],input=loadsplit(p).tobytes()),'u1').reshape(g.shape)>0
                    if (p.parent/f'score_{a}.json').is_file():
                        avg=float(np.mean((pred&g).sum((1,2))/(pred|g).sum((1,2))))
                        assert abs(avg-read(p.parent/f'score_{a}.json')['avg']['iou'])<1e-6
                    masks.append(pred)
                votes=np.sum(masks,axis=0)>=2
                for key,r in regions.items():
                    wrong=(votes if key=='extra' else ~votes)&r
                    row[key+'_'+a]=int(wrong.sum())/int(r.sum()) if r.any() else None
            rows.append(row)
    write(home/'data','transfer',rows,list(rows[0])[:6]+[k+'_'+a for k in regions for a in 'AFDO'])
    for k in regions:
        for a in 'AFDO':
            x=[r[k+'_'+a] for r in rows if r.get(k+'_'+a) is not None]
            if x: print(k,a,len(x),round(fmean(x),5))
if __name__=='__main__':run()
