"""Freeze predictions with no access to reference targets. Scores use unscaled PR-IQA."""
from trust7_common import *
import gate,cv2 as cv
from hq25_post import center
from scipy.stats import rankdata
cv.setNumThreads(2)
def rgb(path):return np.asarray(Image.open(path).convert('RGB'),dtype='f')/255.
def rank(x):return (rankdata(x).reshape(x.shape)/x.size).astype('f')
def gradient(im):
    y=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    return cv.GaussianBlur(abs(y-cv.GaussianBlur(y,(0,0),1.5)),(0,0),2)
def go(t):
    d=dest/t['name'];j=json.loads((d/'score.json').read_text())
    assert inputs(t)==j['inputs']
    assert all(j[k]==digest(d/(k+'.npy')) for k in ['A','V'])
    qa,qv=[np.load(d/(k+'.npy')) for k in ['A','V']]
    a,v=[rgb(t[k]) for k in ['A','V']]
    m=np.load(t['mask']);edge=m['edge']
    if t['tag']=='high':
        obs=m['seen']&~edge
        novel=~m['seen']&~edge
        h=base/t['scene']
        assert np.max(abs(v-center(h/'video/24.png')))<.51/255
        assert np.max(abs(a-center(h/'A/24.png')))<.51/255
        b,c=center(t['prev']),center(t['a_prev'])
    else:
        obs,novel=m['visible'],m['new']
        b,c=rgb(t['prev']),rgb(t['a_prev'])
    assert (obs.astype(int)+novel+edge==1).all()
    assert obs.sum()>500 and novel.sum()>100
    flow=gate.temporal(v[:,:,::-1],b[:,:,::-1]).astype('f')
    fa=gate.temporal(a[:,:,::-1],c[:,:,::-1]).astype('f')
    bias=np.median((v-a)[obs],0).clip(-.15,.15)
    adjusted=np.clip(v-bias,0,1)
    gap=qv-qa
    # Prespecified label-free controls. All evaluated at matched budgets.
    scores=dict(quality=qv,defect=-qa,margin=gap,temporal=flow,contrast=flow-fa,
                compatible=rank(gap)+rank(flow),detail=gradient(v)-gradient(a),
                near=-cv.distanceTransform((~obs).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE))
    assert all(np.isfinite(x).all() and x.shape==obs.shape for x in scores.values())
    # Previous decision threshold, evaluated separately at its actual coverage.
    keep=(qv>=np.median(qv))&(qv>qa)
    zones=np.where(edge,1,np.where(novel,2,0)).astype('uint8')
    np.savez_compressed(d/'policy.npz',**scores,original=keep,zones=zones,adjusted=adjusted)
    return dict(name=t['name'],scene=t['scene'],angle=t['angle'],tag=t['tag'],inputs=j['inputs'],
        policy=digest(d/'policy.npz'),bias=bias.tolist(),n=int(novel.sum()),candidates=list(scores))
if __name__=='__main__':
    records=[go(t) for t in trials()]
    (dest/'frozen.json').write_text(json.dumps(dict(code=digest(Path(__file__)),records=records),indent=2))
    print([(r['name'],r['n']) for r in records])
