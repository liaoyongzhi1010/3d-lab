"""Independent audit of the small camera-conditioned diagnostic. Never pool with the main run."""
from pathlib import Path
import ast,csv
from statistics import mean
import stats78 as s
from plate78 import ARCHIVE
def run():
    cases=next(ast.literal_eval(n.value) for n in ast.parse((s.ROOT/'fields78.py').read_text()).body
               if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='PRIORITY')
    assert len(set(cases))==len(cases)==8
    out=[]
    for key in cases:
        part,tag=key.split('/')
        split='main' if part=='.' else part
        prev=s.PREVIOUS/part
        base=s.ROOT/part
        new=s.ROOT/'conditioned'/part
        row,=[r for r in s.load(prev/'plan.json') if r['id']+'-'+str(r['seed'])==tag]
        script=s.sha(s.PREVIOUS/'score77.py')
        renderer=s.sha(s.ROOT/'fields78.py')
        prior,_=s.verify_pair(prev,base,ARCHIVE,row,split,script,renderer,False)
        gt=s.targets(prev,ARCHIVE,row,split)
        # The nominal rig was provided as a conditioning signal. The output rig
        # remains predicted. Verify its geometry as a predicted (non-fixed) rig.
        data=s.verify_model(new,row,{},gt,script,renderer=None,nominal=False)
        for a in 'FA':
            item=s.load(new/'fields'/tag/(a+'-field.json'))
            assert item['mode']=='pose-conditioned' and item['pilot_script']==s.sha(s.ROOT/'posed78.py')
            assert item['script']==renderer and item['checkpoint']==s.DA3_CHECKPOINT
            assert item['id']==row['id'] and item['seed']==row['seed'] and item['model']=='DA3-GIANT-1.1'
            assert item['splats']>0 and item['mask_sha']==s.sha(prev/'fields'/tag/(a+'-masks.png'))
            assert item['alpha']==s.sha(new/'fields'/tag/(a+'-alpha.png')) and item['median_ray_error_px']<5
            rec=dict(split=split,tag=tag,arm=a,ray_error_px=item['median_ray_error_px'])
            for target,(score,angle) in [('fs',prior['FS_'+a]),('da',prior['DA3_'+a]),('pose',data['FS_'+a])]:
                rec[target+'_deg']=angle
                for name,x in zip(s.METRICS,score.mean(0)):
                    rec[target+'_'+name]=float(x)
            out.append(rec)
    with (s.ROOT/'pilot.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    for a in 'FA':
        rows=[r for r in out if r['arm']==a]
        for m in ('fs','da','pose'):
            print(a,m,*(round(mean(r[m+'_'+k] for r in rows),5) for k in ('deg','iou','lpips','psnr','union_psnr')))
        for m in ('fs','da'):
            print('  pose vs',m,sum(r['pose_iou']>r[m+'_iou'] and r['pose_lpips']<r[m+'_lpips'] for r in rows),'both improved of',len(rows))
if __name__=='__main__':run()
