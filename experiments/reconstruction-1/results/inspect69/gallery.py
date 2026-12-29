"""Build a local six-view browser. No network, external libraries or web service."""
import json,csv
from pathlib import Path
p=Path(__file__).resolve().parent
def get(file):
    return json.loads((p/file).read_text(encoding='utf8'))
plan=get('plan.json')
rows=[]
for t in plan:
    i=t['id']
    m=get('conditions/'+i+'/meta.json')
    for s in t['seeds']:
        key=f'{i}-{s}'
        rec={'id':i,'label':t['label'],'seed':s,'name':key,'clip':round(100*m['clipped']/m['common'],1),'paths':{},'score':{}}
        for a in 'AFDO':
            f=next((d for d in ['runs/','archive/inspect65/runs/','archive/inspect66/runs/'] if ((d=='runs/')==(a in 'DO')) and (p/d/key/(a+'.json')).is_file() and (p/d/key/(a+'.png')).is_file()),None)
            if not f: continue
            path=f+key+'/'
            rec['paths'][a]=path+a+'.png'
            file=path+'score_'+a+'.json'
            if (p/file).is_file():
                rec['score'][a]=get(file)['avg']
        rows.append(rec)
data=json.dumps(dict(samples=rows,boxes=get('boxes.json')),ensure_ascii=False,separators=(',',':'))
html=(p/'gallery_template.html').read_text(encoding='utf8').replace('__DATA__',data)
tmp=p/'index.tmp'
tmp.write_text(html,encoding='utf8')
tmp.replace(p/'index.html')
