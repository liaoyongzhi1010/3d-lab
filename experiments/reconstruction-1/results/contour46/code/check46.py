"""Run additional controls only after the corresponding image hash has been finalized."""
from eval46 import *
from quality46 import evaluate as quality

if __name__=='__main__':
    assert 'A6000' in torch.cuda.get_device_name()
    todo=[]
    for arg in sys.argv[1:]:
        keys,cases=arg.split(':')
        todo.extend((D/case,k) for case in cases.split(',') for k in keys if k!='V')
    end=time.monotonic()+2600
    models=build()
    while todo:
        for d,key in todo[:]:
            if not (d/(key+'.json')).exists():continue
            if not (d/('measure_'+key+'.json')).exists():evaluate(*models,d,key)
            if not (d/('quality_'+key+'.json')).exists():
                with torch.no_grad():quality(models[1],d,[key])
            todo.remove((d,key))
        if time.monotonic()>end:raise RuntimeError(todo)
        if todo:time.sleep(4)
