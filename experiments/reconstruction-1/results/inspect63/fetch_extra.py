"""Assemble archived A and F scores. Only exact matches by hash, camera and seed."""
from pathlib import Path
import json,hashlib,csv
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    cases=sorted(set(r['id'] for r in csv.DictReader(open('visibility.csv')) if r['group']=='additional'))
    assert len(cases)==35
    output={}
    for i in cases:
        b=Path('../inspect62/cases')/i
        s=read(b/'source.json')
        raw=(Path('..')/s['paths']['F']).parent
        assert s['scale']==.75 and s['steps']==36
        rec=dict(input=s['sha']['input'],seed=s['seed'],GT=s['sha']['GT'])
        for a in 'AF':
            q=read(raw/('score_'+a+'.json'))
            assert q['sha']==sha(b/(a+'.png'))==s['sha'][a] and q['gt']==s['sha']['GT'],i
            assert q['seed']==s['seed'] and q['arm']==a and len(q['views'])==6
            rec[a]=dict(rgb=q['sha'],**{k:[z[k] for z in q['views']] for k in ['met3r','lpips','err1','iou']})
        output[i]=rec
    Path('additional.json').write_text(json.dumps(output,indent=1))
    print(len(output),'sets retrieved')
if __name__=='__main__':main()
