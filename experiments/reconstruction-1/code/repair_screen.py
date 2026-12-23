"""Rank seed 42 by the area of a connected foreground conflict. No scan access."""
from repair_pool import SPLIT, NEW, ROOT, OUT
from four_way import NAMES
from conflicts import project, audit, from_rgb
from PIL import Image, ImageDraw
import cv2
import numpy as np
import csv
import sys
import time

def frames(folder):
    a=np.asarray(Image.open(folder/'views.png').convert('RGB'))
    return a.reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)


def ref(obj):
    f=Image.open(obj/'reference.png').convert('RGBA')
    out=Image.new('RGB',f.size,(127,)*3)
    out.paste(f,mask=f.getchannel('A'))
    return out


def component(errors):
    best=(0,0,0,0,0,0)
    for i,err in enumerate(errors):
        if not err.any():
            continue
        _,labels,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(err.astype('uint8'),np.ones((7,7),'uint8')))
        for j,(x,y,w,h,_) in enumerate(stats[1:],1):
            best=max(best,(int((err&(labels==j)).sum()),i,int(x),int(y),int(w),int(h)))
    return best


def prepare(obj,pixels):
    folder=obj/'A/42'
    m=from_rgb(folder/'fusion48',12)
    err=audit(m,pixels,3)
    err2=audit(from_rgb(folder/'fusion48',20),pixels,3)
    best=component(err&err2)
    n,k,x,y,w,h=best
    imgs=[ref(obj)]+[Image.fromarray(z) for z in frames(folder)]
    if n>0:
        ImageDraw.Draw(imgs[k+1]).rectangle((x,y,x+w,y+h),outline='#ff0020',width=2)
    return [obj.parent.name,obj.name,*best,int(err.sum())],imgs


def run():
    pixels=project(224)
    have={}
    start=time.monotonic()
    while True:
        changed=False
        for split in ['thin','repro','vehicles','evaluation',SPLIT]:
            for path in sorted((ROOT/split).glob('*/A/42/generate.json')):
                obj=path.parents[2]
                if obj.name in NAMES or obj.name in have:
                    continue
                row,images=prepare(obj,pixels)
                have[obj.name]=(row,images)
                print(*row,flush=True)
                changed=True
        if changed:
            ranked=sorted(have.values(),key=lambda r:-r[0][2])
            with (OUT/'screen.csv').open('w') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow('split object pixels view0 x y width height rejected'.split())
                w.writerows(v[0] for v in ranked)
            for group,r in [('new',[p for p in ranked if p[0][0]==SPLIT]),('top',ranked[:7])]:
                if not r:
                    continue
                h=161
                grid=Image.new('RGB',(h*7,h*len(r)),'white')
                for i,(row,imgs) in enumerate(r):
                    for j,img in enumerate(imgs):
                        grid.paste(img.resize((h-2,h-2),Image.Resampling.LANCZOS),(j*h,i*h))
                grid.save(OUT/(group+'.jpg'),quality=93,subsampling=0)
        if all(n in have for n in NEW) or time.monotonic()-start>600:
            break
        time.sleep(4)


if __name__=='__main__':
    run()
