"""Fresh GSO cases for 3.1. Original Zero123++ only, fixed seed 42."""
from track_screen import D, board, compare, read, ROOT, DATA
import repair_pool, sys, csv
from suite import jobs, record, synth
SPLIT='zero31'
NAMES=['OVAL_XYLOPHONE','Grreat_Choice_Dog_Double_Dish_Plastic_Blue','HAMMER_PEG','GEOMETRIC_SORTING_BOARD','HAMMER_BALL','POUNDING_MUSHROOMS','DINING_ROOM_CLASSIC','OWL_SORTER']
def cases():
    for i,n in enumerate(NAMES,69):
        yield i,SPLIT,n
def show():
    rows=[]
    with (D/'fresh.csv').open('w') as f:
        w=None
        for i,g,n in cases():
            if not (ROOT/g/n/'A/42/generate.json').exists():continue
            row,imgs=read(i,g,n)
            if w is None:
                w=csv.DictWriter(f,fieldnames=row)
                w.writeheader()
            w.writerow(row)
            rows.append((str(i),imgs))
    if rows: board(rows,180).save(D/'fresh.jpg',quality=95,subsampling=0)
if __name__=='__main__':
    if sys.argv[1]=='assets':
        repair_pool.SPLIT=SPLIT
        repair_pool.NEW=NAMES
        repair_pool.get_assets()
        for _,g,n in cases():assert (ROOT/g/n/'ready.json').is_file(),n
    if sys.argv[1]=='gen':
        tasks={a.out.name:a for a in jobs(SPLIT,['A']) if a.seed==42}
        for i,g,n in cases():
            if n in tasks and (ROOT/g/n/'ready.json').is_file():
                record(tasks[n],'generate',synth)
                show()
    if sys.argv[1]=='compare':
        for i,g,n in cases():
            if str(i) in sys.argv[2:]:compare(i,g,n,42)
