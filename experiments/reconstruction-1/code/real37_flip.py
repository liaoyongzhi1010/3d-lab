"""Use test-time equivariance as evidence for the reliability of each depth constraint."""
import sys, json, hashlib, torch, cv2, numpy as np
from PIL import Image, ImageOps
from real37_geometry import D, predict, ft, grid, calibrate, project, model_tgs


def reflect(params):
    # Camera's right axis is world +Y. A mirror M=diag(1,-1,1) produces
    # M*R*M for a Gaussian's orientation, preserving its diagonal scales.
    x,q,s,o=params
    return x*ft([1,-1,1]),q*ft([1,-1,1,-1]),s,o


def run(net,c):
    d=D/c
    img=Image.open(d/'input.png').convert('RGBA')
    src=hashlib.sha256((d/'input.png').read_bytes()).hexdigest()
    assert src==json.loads((d/'calibration.json').read_text())['input']
    mask=ft(np.asarray(img.getchannel('A'),dtype='f')/255)
    prior=predict(net,ImageOps.mirror(img))
    other,stats=calibrate(prior,mask.flip(1))
    project(d,'flip',reflect(other),mask)
    a=np.load(d/'opt.npz')
    b=np.load(d/'flip.npz')
    m,n=a['mask'],b['mask']
    both=m&n
    union=m|n
    # Trust requires both silhouettes and similar projected depth. A stable empty
    # region may also be reliable, except near a disputed contour.
    stable=both*np.exp(-np.abs(a['depth']-b['depth'])/.12)
    reliability=stable+(~union).astype('f')
    iou=both.sum((1,2))/union.sum((1,2))
    depth_agree=stable.sum((1,2))/union.sum((1,2))
    weights=[]
    for r,g,w in zip(reliability,depth_agree,a['weight']):
        local=cv2.GaussianBlur(cv2.erode(r,np.ones((5,5),np.uint8)),(0,0),3.)
        weights.append(w*(.12+.88*local)*np.clip(g/.60,.20,1.))
    weights=np.stack(weights).clip(0.,1.)
    assert np.all(weights<=a['weight']+1.e-6)
    for tag,arr in [('stable-weight',weights),('stable-conf',stable)]:
        Image.fromarray(np.rint(grid(arr)*255).astype('uint8')).save(d/(tag+'.png'))
    stats.update(input=src,iou=iou.tolist(),depth_agree=depth_agree.tolist())
    (d/'stability.json').write_text(json.dumps(stats,indent=2))
    print('FLIP',c,round(iou.mean(),3),round(depth_agree.mean(),3),flush=True)


if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    net=model_tgs()
    for key in sys.argv[1:]:
        run(net,key)
