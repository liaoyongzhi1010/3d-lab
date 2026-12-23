"""Post-hoc readout only. Count sizable enclosed openings in three re-rendered alpha masks."""
from den39_failures import *
import csv,cv2
def measure():
    rows=[]
    for c in OBJECTS:
        d=F/c
        for k in [a+b for b in ['','-border'] for a in ['A42','B42','G42','GT']]:
            rec=read(d/(k+'-field.json'))
            assert sha(d/(rec['arm']+'.png'))==rec['source'] and sha(d/(k+'-field.png'))==rec['render']
            alpha=np.asarray(Image.open(d/(k+'-alpha.png')))
            assert alpha.shape==(320,960)
            for i,(az,el) in enumerate(rec['angles']):
                tile=alpha[:,i*320:(i+1)*320]
                for threshold in [.35,.50,.65]:
                    bg=tile<=255*threshold
                    _,_,reg,_=cv2.connectedComponentsWithStats(bg.astype('uint8'),connectivity=4)
                    areas=sorted([int(p) for x,y,w,h,p in reg[1:] if x>0 and y>0 and x+w<320 and y+h<320],reverse=True)
                    rows.append(dict(obj=c,arm=k,azimuth=az,elevation=el,alpha=threshold,
                       n40=sum(x>=40 for x in areas),n90=sum(x>=90 for x in areas),n180=sum(x>=180 for x in areas),
                       area_ge90=sum(x for x in areas if x>=90),areas=' '.join(str(x) for x in areas[:8]),
                       splats=rec['splats'],mean_rotation_error=round(rec['poses_mean_error_deg'],4),source_hash=rec['source']))
            print(c,k,' '.join(str(x['n90']) for x in rows[-9:] if x['alpha']==.5),flush=True)
    with (F/'openings.csv').open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':measure()
