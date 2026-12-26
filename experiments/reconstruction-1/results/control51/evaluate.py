"""After inference only. Score on archived targets with chapter47 evaluation code and paths."""
from score import build,score,D,Path,os,sys,time,sha,read,shutil
out=Path(os.environ['OUT']);src=Path(os.environ['PRE'])
models=build()
todo=[(i,k) for i in sys.argv[2:] for k in sys.argv[1]]
end=time.monotonic()+1100
while todo:
    for i,k in todo.copy():
        d=out/i
        if not (d/(k+'.json')).exists():continue
        for f in ('source.json','GT.png','gt-mask.png','input.png','reference.png'):
            if not (d/f).exists():shutil.copyfile(src/i/f,d/f)
            assert sha(src/i/f)==sha(d/f)
        if not (d/('score_'+k+'.json')).exists():score(d,k,*models)
        todo.remove((i,k))
    assert time.monotonic()<end
    if todo:time.sleep(3)
