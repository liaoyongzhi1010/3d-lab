"""Quantitative raw pixel-difference maps for visualization only. No inputs to inference."""
from den39_plan import D,CASES,SEEDS,Image,json,sys
import time,numpy as np,cv2
def diff(c,s,a):
    d=D/c
    key=f'{a}{s}'
    if (d/f'diff{key}.json').exists():return
    def rgb(t):return np.array(Image.open(d/f'{t}{s}.png').convert('RGB'),dtype='f')
    x,y=rgb('B'),rgb(a)
    residual=np.abs(x-y).mean(-1)
    values=residual.reshape(3,320,2,320).transpose(0,2,1,3).reshape(6,320,320)
    # For every case, maximize mean absolute change in a 96-pixel window.
    boxes=[]
    for i,arr in enumerate(values):
        u=cv2.integral(arr)
        score=(u[96:,96:]-u[96:,:-96]-u[:-96,96:]+u[:-96,:-96])/96**2
        y0,x0=map(int,np.unravel_index(score.argmax(),score.shape))
        boxes.append(dict(view=i,x=x0,y=y0,window_mae=float(score.max()),mae=float(arr.mean())))
    # White at 255/8 RGB intensity units, black at zero. Read in original coordinates.
    heat=np.clip(np.rint(residual*8),0,255).astype('uint8')
    Image.fromarray(heat).save(d/f'diff{key}.png')
    (d/f'diff{key}.json').write_text(json.dumps(boxes))
if __name__=='__main__':
    for step in range(240):
        for c in CASES:
            for s in SEEDS:
                for a in 'GK':
                    if (D/c/f'{a}{s}.json').exists():diff(c,s,a)
        done=len(list(D.glob('*/diff*.json')))
        if done==72 or '--wait' not in sys.argv:break
        time.sleep(4)
    print('DIFF',done)
