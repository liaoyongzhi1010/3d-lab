"""Control study of padded RGB, held-back source strip calibration and two first-frame crops."""
from width_source import padded
assert padded
import numpy as np,torch,json,sys,hashlib
from pathlib import Path
import width_fit as base
from width_fit import out,rep,idx,f,camera
from unittest.mock import patch
sha=hashlib.sha256(Path(__file__).read_bytes()+Path(base.__file__).read_bytes()).hexdigest()
dev=['Equal','Mix','Safe']
common=['Equal','NoVideo','NoProbe','OneCrop']
original=base.targets
def data(k,b,gen):
    result=original(k,b,gen)
    return {i:values+[f.image(b/'A'/f'{i:02}.png')] for i,values in result.items()}
def target(g,W,V,U,unseen,cap,A):
    if g=='Equal':return V
    reference=W if g=='OneCrop' else .5*(A+W)
    if g=='NoVideo':beta=0.
    elif g=='NoProbe':beta=.30
    else:beta=cap
    delta=U-reference
    if g=='Safe' or (g in ['NoProbe','OneCrop'] and method=='Safe'):
        delta=.18*torch.tanh(delta/.18)
    return torch.where(unseen,reference+beta*delta,W)
def getlock():
    p=json.loads((rep/'padlock.json').read_text())
    assert p['sha']==sha
    return p
def fit(test):
    global method
    method=getlock()['primary'] if test else 'Mix'
    groups=common+[method] if test else dev
    with patch.object(base,'target',target),patch.multiple(base,sha=sha,targets=data):
        for n in idx(test):base.fit(n,test,groups)
def lock():
    from region500_metrics import load
    values={r['group']:r for r in load(rep/'dev_macro.csv') if r['region']=='unseen'}
    def regret(g):
        return sum(max(0,max(float(values[b][m])*s for b in ['W','Equal'])-float(values[g][m])*s)
                   for m,s in [('psnr',1),('ssim',50),('lpips',-1/.03)])
    losses={g:regret(g) for g in dev[1:]}
    config=dict(sha=sha,primary=min(losses,key=losses.get),losses=losses,controls=common,region='unseen',indices=idx(True))
    (rep/'padlock.json').open('x').write(json.dumps(config,indent=2))
    print(config)
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='fit':fit(sys.argv[2]=='test')
    else:
        import width_eval as ev
        ev.sha=sha
        test=sys.argv[2]=='test'
        ev.score(test,['A','B','W']+(common+[getlock()['primary']] if test else dev),sys.argv[2])
