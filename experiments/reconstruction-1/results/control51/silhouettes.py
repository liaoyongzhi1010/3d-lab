"""Mask audit on completed images. Counts raster discrepancies, not repaired parts."""
import csv,os,json,statistics
from pathlib import Path
from score import grid,mask,np
src=Path(os.environ['PRE']);boxes=json.loads(Path('regions.json').read_text())
dst=Path('raw')
rows=[];agg=[]
samples=json.loads(Path('samples.json').read_text())
for i in (samples['dev']+' '+samples['scans']+' '+samples['synth']).split():
    truth=grid(src/i/'gt-mask.png')[...,0]>0
    fixed=np.stack([mask(t) for t in grid(src/i/'F.png')])
    ours=np.stack([mask(t) for t in grid(dst/i/'D.png')])
    for key,im,base in [('F',fixed,src),('D',ours,dst)]:
        measures=json.loads((base/i/('score_'+key+'.json')).read_text())
        for j in range(6):
            assert abs(measures['views'][j]['iou']-(truth[j]&im[j]).sum()/(truth[j]|im[j]).sum())<1e-7
    for j in range(6):
        b=boxes.get(i,{}).get(str(j+1))
        for scope,(x,y,w,h) in [('full',(0,0,320,320))]+([('box',b)] if b else []):
            t,f,d=[a[j,y:y+h,x:x+w] for a in (truth,fixed,ours)]
            gain=int(((t!=f)&(t==d)).sum());loss=int(((t==f)&(t!=d)).sum())
            err_f=int((t!=f).sum());err_d=int((t!=d).sum())
            assert err_f-err_d==gain-loss
            rows.append(dict(id=i,v=j+1,area=scope,pixels=t.size,fixed_error=err_f,adaptive_error=err_d,
               corrected=gain,introduced=loss,net=gain-loss,fp_removed=int((~t&f&~d).sum()),fn_filled=int((t&~f&d).sum())))
    q={k:sum(x[k] for x in rows if x['id']==i and x['area']=='full') for k in list(rows[0])[3:]}
    agg.append(dict(id=i,**q))
assert len(agg)==26
for p,lines in [('silhouettes.csv',rows),('shape_by_object.csv',agg)]:
    with open(p,'w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(lines[0]),lineterminator='\n');wr.writeheader();wr.writerows(lines)
print(sum(x['net']>0 for x in agg),{k:sum(x[k] for x in agg) for k in list(agg[0])[1:]})
