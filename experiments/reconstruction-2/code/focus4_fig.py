"""Compare unaltered outputs and analyse video edge transfer. Offline only."""
from stretch3_fig import *
from focus4_probe import box
def figure(tag,groups):
    out=base/('f4'+tag)
    out.mkdir(exist_ok=True)
    ims=Image.new('RGB',(210*len(groups),485),'white')
    for i,k in enumerate(groups):
        label(ims,105+i*210,20,k,17)
        for b,r in enumerate(cases()):
            d=base/r['scene']
            x,y=regions[r['n']]
            file=pics(r,24,[k])[k] if ':' not in k else d/(k.replace(':','_')+'.png')
            im=Image.open(file).convert('RGB').crop((x,y,x+160,y+110))
            ims.paste(im.resize((204,140),Image.Resampling.BICUBIC),(i*210+3,37+b*150))
    ims.save(out/'stages.jpg',quality=92,subsampling=0)
if __name__=='__main__':figure(sys.argv[1],sys.argv[2:])

