"""Source-only optimization using the frozen model and foreground of the input."""
from story40_run import *
import real37_geometry as geom
def main():
    assert 'A6000' in torch.cuda.get_device_name()
    net=geom.model_tgs()
    for c in CASES:
        d=F/c
        if (d/'fit.json').exists():
            assert read(d/'fit.json')['input']==sha(d/'input.png')
            continue
        im=Image.open(d/'input.png').convert('RGBA')
        ma=geom.ft(np.asarray(im.getchannel('A'),dtype='f')/255)
        x=geom.predict(net,im)
        x1,stats=geom.calibrate(x,ma)
        stats.update(geom.project(d,'cal',x1,ma))
        stats.update(input=sha(d/'input.png'),depth=sha(d/'cal.png'))
        write(d/'fit.json',stats)
        print(c,round(stats['source_before'],4),round(stats['source_best'],4),stats['accepted'],flush=True)
if __name__=='__main__':main()
