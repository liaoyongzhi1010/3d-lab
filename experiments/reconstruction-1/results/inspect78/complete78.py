"""Complete both arms of the camera-conditioned run. Reuse the frozen eight pilot pairs."""
from posed78 import base,locate,PoseWrapper
import json
if __name__=='__main__':
    base.cv2.setNumThreads(1)
    base.locate=locate
    model=PoseWrapper(base.load_model())
    wrapper=base.ROOT/'posed78.py'
    tasks=sorted(base.jobs(),key=lambda q:q[-1]!='F')
    for key,part,row,a in tasks:
        d=locate(part,row,a)[2]
        out=d/(a+'-field.json')
        if out.exists():
            doc=base.read(out)
            assert doc['script']==base.sha(base.__file__)
            assert doc['mode']=='pose-conditioned' and doc['pilot_script']==base.sha(wrapper)
            if key not in base.PRIORITY: assert doc['completion']==base.sha(__file__)
            continue
        assert key not in base.PRIORITY
        base.make(model,key,part,row,a)
        t=base.read(out)
        t.update(mode='pose-conditioned',pilot_script=base.sha(wrapper),adapter_scale=model.factor,
                 median_ray_error_px=model.median,offset_px=model.displacement,completion=base.sha(__file__))
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(t,indent=2,allow_nan=False));tmp.replace(out)
    print('ALL CONDITIONED',len(tasks),flush=True)
