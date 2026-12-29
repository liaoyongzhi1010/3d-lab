"""Quick review of one finished case while other scenes are still generating."""
from choice_eval import *
from choice_panel import sheet
def review(name,methods):
    t=next(x for x in islice(trials(),6) if x['name']==name)
    rec=next(row for row in json.loads((dest/'frozen.json').read_text())['records'] if row['name']==name)
    imgs,_,_=load_scene(t,rec,methods)
    out=BASE/'preview'/'_'.join(methods)
    out.mkdir(parents=True,exist_ok=True)
    sheet(out/(name+'.jpg'),[(t,imgs)],methods)
if __name__=='__main__':
    import sys
    review(sys.argv[1],sys.argv[2:])
