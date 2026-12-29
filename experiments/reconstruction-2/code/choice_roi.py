"""Secondary ROI checks. Fixed display boxes, no generator input."""
from choice_eval import *
from choice_panel import sheet

def audit(methods):
    ts = list(islice(trials(),6))
    frozen=json.loads((dest/'frozen.json').read_text())['records']
    meta={r['name']:r for r in frozen if r['tag']=='high'}
    out=BASE/'tables'/'_'.join(methods)
    manifest=json.loads((out/'manifest.json').read_text())
    results=[]
    for i,t in enumerate(ts):
        name=t['name']
        im,masks,ids=load_scene(t,meta[name],methods)
        assert ids['sha256']==manifest['scenes'][i]['sha256']
        l,y,r,b=box(name)
        roi=np.zeros_like(masks['new'])
        roi[y-TOP:b-TOP,l:r]=True
        edges_by_method={k:contours(v) for k,v in im.items()}
        for method in methods:
            if method in ('genrec','gen3c'):
                vf=BASE/name/method/'valid.npy'
                if vf.is_file():assert np.load(vf)[VALID].all(),vf
            for key in ('all','visible','edge','new'):
                selected=roi&masks[key]
                err=im[method][VALID].astype(float)-im['gt'][VALID].astype(float)
                psnr=10*np.log10(255**2/max(1.e-10,np.square(err[selected]).mean())) if selected.any() else ''
                edge=edge_stats(edges_by_method['flash'],edges_by_method['gt'],edges_by_method[method],selected)
                results.append(dict(name=name,method=method,region=key,pixels=int(selected.sum()),psnr=psnr,**edge))
    write_csv(out/'roi.csv',results)
    scores=list(csv.DictReader((out/'scenes.csv').open()))
    # Per-scene paired differences. Positive always means improvement.
    fields=['psnr','ssim','lpips']
    pairs=[]
    for k in methods:
        for ref in methods:
            if k==ref:continue
            for region in REGIONS:
                lookup={(row['name'],row['method']):row for row in scores if row['region']==region}
                delta=np.array([[(float(lookup[name,k][f])-float(lookup[name,ref][f]))*(-1 if f=='lpips' else 1)
                                for f in fields] for name in FOCUS])
                pairs.append(dict(method=k,reference=ref,region=region,**{
                    'gain_'+f:delta[:,j].mean() for j,f in enumerate(fields)},**{
                    'wins_'+f:int((delta[:,j]>0).sum()) for j,f in enumerate(fields)},
                    wins_all=int((delta>0).all(axis=1).sum())))
    write_csv(out/'paired.csv',pairs)
if __name__=='__main__':
    import sys
    audit(sys.argv[1:])
