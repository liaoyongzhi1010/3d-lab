"""Supplement only. Common foreground depends on the predictions. No ranking by this diagnostic."""
from analyze82 import BASE,ROOT,GEO,read,sha,dump,np
from PIL import Image
def load(p,h):
    assert sha(p)==h
    return np.array(Image.open(p))
def analyze():
    stats=[]
    for row in read(BASE/'plan.json'):
        key=row['id']+'-'+str(row['seed'])
        truth=BASE/'gt'/row['id'];geod=GEO/'geo'/key
        g=read(geod/'record.json');t=read(truth/'meta.json')
        ga=load(geod/'alpha.png',g['alpha'])
        gt=load(truth/'novel.png',t['rgb']);ta=load(truth/'mask.png',t['mask'])
        geo=np.hstack([load(geod/('N%d.png'%(i+1)),v) for i,v in enumerate(g['render'])])
        for method,path in [('FS-old',BASE),('FS-full',ROOT)]:
            fsdir=path/'fields'/key
            m=read(path/'novel'/key/'metrics.json')['F']
            fs=load(fsdir/'F-field.png',m['render'])
            fa=load(fsdir/'F-alpha.png',m['alpha'])
            mask=np.minimum.reduce([ta,ga,fa])
            assert mask.shape==(320,1920) and gt.shape==geo.shape==fs.shape==(320,1920,3)
            for thr in [127,191,242]:
                valid=mask>thr
                d=dict(key=key,object=row['id'],seed=row['seed'],method=method,alpha_gt=thr,pixels=int(valid.sum()))
                for name,x in [('fs',fs),('geo',geo)]:
                    d[name+'_mae']=float(np.abs(x[valid].astype(float)-gt[valid]).mean()) if valid.any() else None
                stats.append(d)
    dump('overlap',stats)
    for m in ['FS-old','FS-full']:
        for thr in [127,191,242]:
            sub=[v for v in stats if v['method']==m and v['alpha_gt']==thr and v['pixels']]
            print(m,thr,len(sub),sum(x['fs_mae']<x['geo_mae'] for x in sub),np.round([np.mean([r[n+'_mae'] for r in sub]) for n in ['fs','geo']],3))
if __name__=='__main__':analyze()
def summary():
    import csv
    def rows(s):
        return list(csv.DictReader((ROOT/(s+'.csv')).open(encoding='utf-8-sig')))
    table={(t['key'],t['method']):t for t in rows('pairs')}
    result=[]
    for r in rows('overlap'):
        if r['method']!='FS-full' or int(r['alpha_gt'])!=242:continue
        key=r['key']
        def delta(m):
            return float(table[key,'FS-full'][m])-float(table[key,'GeoLRM'][m])
        diff=float(r['fs_mae'])-float(r['geo_mae'])
        mask=np.asarray(Image.open(BASE/'gt'/r['object']/'mask.png'))
        coverage=int(r['pixels'])/float((mask>242).sum())
        result.append(dict(**r,coverage=coverage,mae_delta=diff,iou_delta=delta('iou'),lpips_delta=delta('lpips'),
            fs_mae_win=int(diff<0),geo_both_win=int(delta('iou')<0 and delta('lpips')>0)))
    assert len(result)==78
    dump('inside',result)
    print('both events',sum(t['fs_mae_win']*t['geo_both_win'] for t in result), 'mean coverage',np.mean([t['coverage'] for t in result]))
    a=np.stack([[t['mae_delta'] for t in result if t['object']==o] for o in sorted({t['object'] for t in result})])
    print('objects',sum(a.mean(1)<0),'all3',sum((a<0).all(1)),'CI',np.quantile(a.mean(1)[np.random.default_rng(314159).integers(26,size=(20000,26))].mean(1),[.025,.975]))
if __name__=='__main__':summary()
