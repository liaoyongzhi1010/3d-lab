"""Export individual lossless tiles and a common-scale diagnostic, separate from inference."""
from depth35_core import *
import shutil
TAGS=['raw','si','sida','sharp','tgs','tgsda','tre','treda','gt']
def export(c):
    d=where(c)
    for name in TAGS:
        target=d/'tiles'/name
        target.mkdir(exist_ok=True,parents=True)
        if name=='gt':src=X/c/'truth.npz'
        elif name=='raw':src=X/c/'si/geometry.npz'
        else:src=d/(name+'.npz')
        with np.load(src) as f:
            depth,mask=f['depth'],f['mask']
        im=encode(depth,mask)
        if name in ('gt','raw'):
            im.save(d/('GTdepth.png' if name=='gt' else name+'.png'))
        else:assert np.array_equal(np.asarray(im),np.asarray(Image.open(d/(name+'.png'))))
        grid=np.asarray(im)
        for i in range(6):
            x,y=i%2*320,i//2*320
            tile=grid[y:y+320,x:x+320]
            assert np.array_equal(tile[:,:,3]>127,mask[i])
            Image.fromarray(tile).save(target/f'V{i+1}.png')
        if name=='raw':continue
        # Shared camera-Z range and foreground mask, purely for visual comparison.
        t=np.clip((depth-1.4)/1.2,0,1)
        colors=np.array([[252,231,123],[86,217,192],[80,144,222],[120,85,184]],np.float32)
        col=np.stack([np.interp(t,[0,.33,.67,1],r) for r in colors.T],axis=3)
        col[~mask]=[19,32,47]
        Image.fromarray(np.round(col).astype('uint8').reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)).save(d/(name+'-fixed.png'))
    print('CHECKED',c,len(TAGS)*6,flush=True)
if __name__=='__main__':
    for c in sys.argv[1:] or CASES:export(c)
