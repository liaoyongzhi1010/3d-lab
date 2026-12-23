"""Independent checks. Only this stage reads GT, masks or held-out poses for scoring."""
from story40_run import *
from story40_recon import jobs
from four_eval import covisible
from depth34_eval import ssim
from den39_eval import images
from real37_eval import mask,agreement
import cv2,csv

def csvfile(name,rows):
    f=F/(name+'.csv')
    with f.open('w') as z:
        w=csv.DictWriter(z,list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:round(v,9) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def counts(m,limit=90):
    _,_,st,_=cv2.connectedComponentsWithStats((~m).astype('uint8'),connectivity=4)
    return int(sum(x>0 and y>0 and x+w<320 and y+h<320 and p>=limit for x,y,w,h,p in st[1:]))
def iou(a,b):return (a&b).sum()/(a|b).sum()
def score(c,key):
    d=F/c; check=read(d/(key+'.json'))
    assert sha(d/(key+'.png'))==check['rgb']
    if key[0] in 'ABGCD':
        assert check['input']==sha(d/'input.png') and check['reference']==sha(d/'reference.png')
        assert check['steps']==36 and check['seed']==int(key[1:]) and check['arm']==key[0]
        if key[0]!='A':assert check['depth']==sha(d/('raw.png' if key[0] in 'BG' else 'cal.png'))
        if key[0]=='G':
            assert check['links']==sha(d/'links.npz') and check['active']==25 and check['test']['peer_signal']>0
            assert [x['index'] for x in check['trace'] if x.get('modified',0)]==list(range(3,28))
        if key[0]=='D':assert len(check['trace'])==36
    known=images(d/'REF.png')
    rgb=images(d/(key+'.png'))
    m=np.stack([mask(a) for a in rgb]);assert m.any((1,2)).all()
    src,dst=covisible(d/'truth.npz')
    with np.load(d/'truth.npz') as z:
        gt=z['mask'];nv=z['novel']
    diag,panel=agreement(m)
    Image.fromarray(panel).save(d/(key+'-rays.png'))
    a,b=m.flatten()[src],m.flatten()[dst]
    fgss=[ssim(x,y,t) for x,y,t in zip(rgb,known,gt)]
    ps=[-10*np.log10(max(1e-12,np.mean(((x[t].astype('f')-y[t])/255)**2))) for x,y,t in zip(rgb,known,gt)]
    views=[dict(obj=c,key=key,view=i+1,fg_ssim=float(fgss[i]),iou=iou(m[i],gt[i]),unsupported=diag[i]['err1'],
                gap=counts(m[i]),target_gap=counts(gt[i])) for i in range(6)]
    rec=key+'-border'
    meta=read(d/(rec+'-field.json'))
    assert meta['source']==check['rgb'] and meta['render']==sha(d/(rec+'-field.png'))
    alpha=np.asarray(Image.open(d/(rec+'-alpha.png'))).reshape(320,3,320).transpose(1,0,2)/255.
    assert np.isfinite(alpha).all() and (alpha>.5).any((1,2)).all()
    new=[]
    for j,(az,el) in enumerate(meta['angles']):
        for t in [.35,.5,.65]:
            v=alpha[j]>t
            new.append(dict(obj=c,key=key,view=j+1,az=az,el=el,threshold=t,iou=iou(v,nv[j]),
                         n40=counts(v,40),n90=counts(v),n180=counts(v,180),target90=counts(nv[j]),
                         target40=counts(nv[j],40),target180=counts(nv[j],180)))
    sel=[v for v in new if v['threshold']==.5]
    z=dict(obj=c,key=key,source=check['rgb'],conflict=np.mean(a^b),both=np.mean(a&b),miss=np.mean(~(a|b)),
         unsupported=np.mean([q['err1'] for q in diag]),unsupported3=np.mean([q['err3'] for q in diag]),
         iou=np.mean([q['iou'] for q in views]),fg_ssim=float(np.mean(fgss)),fg_psnr=float(np.mean(ps)),
         novel_iou=np.mean([q['iou'] for q in sel]),angle_error=meta['poses_mean_error_deg'],
         gap_error=np.mean([abs(q['n90']-q['target90']) for q in sel]),
         exact_views=sum(q['n90']==q['target90'] for q in sel),
         openings='/'.join(str(q['n90']) for q in sel),truth='/'.join(str(q['target90']) for q in sel))
    assert abs(z['conflict']+z['both']+z['miss']-1)<1e-6
    if key=='REF':assert z['conflict']<.001
    write(d/(key+'-scores.json'),dict(summary=z,views=views,heldout=new))
    print('SCORE',c,key,z['openings'],z['truth'],round(z['novel_iou'],3),flush=True)

def metrics():
    rows=[];v=[];h=[];geom=[]
    for c,key in jobs():
        d=F/c
        if not (d/(key+'-scores.json')).exists():continue
        q=read(d/(key+'-scores.json'));rows.append(q['summary']);v.extend(q['views']);h.extend(q['heldout'])
    if rows:
        for name,items in [('scores',rows),('views',v),('novel',h)]:csvfile(name,items)
    for c in CASES:
        d=F/c
        with np.load(d/'truth.npz') as g:gt=g['mask'];z=g['depth']
        fit=read(d/'fit.json')
        for a in ['raw','cal']:
            with np.load(d/(a+'.npz')) as q:
                m=q['mask'];dep=q['depth']
            delta=(dep-z)[m & gt];offset=np.median(delta)
            geom.append(dict(obj=c,arm=a,depth_hash=sha(d/(a+'.png')),source_fit=fit['source_before' if a=='raw' or not fit['accepted'] else 'source_best'],
                     iou=np.mean([iou(i,j) for i,j in zip(m,gt)]),coverage=(m & gt).sum()/gt.sum(),
                     depth_mae=np.abs(delta-offset).mean(),bias=offset))
    csvfile('geometry',geom)
    print('SCORED',len(rows),flush=True)
    return len(rows)
def main():
    assert 'A6000' in torch.cuda.get_device_name()
    deadline=time.time()+2200
    while True:
        for c,key in jobs():
            d=F/c
            if (d/(key+'-scores.json')).exists() or not (d/(key+'-border-field.json')).exists():continue
            score(c,key)
        if metrics()==110:return
        if time.time()>deadline:raise RuntimeError('unfinished upstream')
        time.sleep(20)
if __name__=='__main__':main()
