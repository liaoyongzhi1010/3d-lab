"""Separate shelf shortlist, never modify the locked main cohort."""
import sys
import detail20_run as d
import detail20_cohort as c,detail20_books as m,detail20_new
base=d.base
orig=base/'books'
if __name__=='__main__':
    c.orig=orig
    pool=d.json.loads((orig/'pool.json').read_text())
    extra=orig/'selected.json'
    if sys.argv[1]=='add':
        items=[dict(pool[int(i)],n=int(i)+200,frame=1) for i in sys.argv[2:]]
        extra.open('x').write(d.json.dumps(items,indent=2))
    c.opts=lambda:d.json.loads(extra.read_text())
    detail20_new.entries=m.entries
    if sys.argv[1]=='add':c.setup()
    else:c.init()
