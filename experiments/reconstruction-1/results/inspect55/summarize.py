"""Validate paired counts and report input-level means (standard library only)."""
import csv,json,statistics as st
from pathlib import Path
def read(s):
    with open(s+'.csv') as f:return list(csv.DictReader(f))
def pairs(split):
    views=read(split+'_views');a=read(split+'_cases')
    ids=list(json.load(open(split+'.json')))
    assert len(a)==2*len(ids) and len(views)==6*len(a)
    result=[]
    for i in ids:
        z=[r for r in a if r['id']==i]
        assert [r['rule'] for r in z]==['baseline','thick']
        for k in ['foreground','false_fg','bridge','largest','flag','clear']:assert z[0][k]==z[1][k]
        for r in z:
            b=[v for v in views if v['rule']==r['rule'] and v['id']==i]
            assert [int(v['view']) for v in b]==list(range(1,7))
            for k in ['foreground','false_fg','bridge','flag','hit','bridge_hit']:
                assert int(r[k])==sum(int(v[k]) for v in b)
            assert (sum(int(v['largest'])>=200 for v in b)>=2)==bool(int(r['clear']))
            for v in b:
                assert int(v['flag'])==round(int(v['foreground'])/5)
                assert int(v['bridge_hit'])<=int(v['hit'])<=int(v['flag'])
            x,y,n=map(int,(r['flag'],r['hit'],r['false_fg']))
            assert abs(float(r['F1'])-2*y/(x+n))<1e-12
        result.append(z)
    return result
def main():
    dev=pairs('dev');allpairs=pairs('test')
    clear=[p for p in allpairs if p[0]['clear']=='1']
    groups={'clear':clear,'clear_synthetic':[p for p in clear if p[0]['id'][0]!='G'],
            'clear_scan':[p for p in clear if p[0]['id'][0]=='G'],
            'any_bridge':[p for p in allpairs if int(p[0]['bridge'])],
            'all':allpairs,'dev':dev}
    rows=[]
    for name,p in groups.items():
        for k in ['bridge_recall','bridge_precision','F1','precision','recall','false_alarm']:
            if name=='all' and k=='bridge_recall':continue
            a,b=([float(z[j][k]) for z in p if z[j][k]!=''] for j in (0,1))
            rows.append(dict(group=name,metric=k,n=len(a),baseline=st.mean(a),thick=st.mean(b),
                increased=sum(v>u for u,v in zip(a,b)),same=sum(v==u for u,v in zip(a,b)),
                decreased=sum(v<u for u,v in zip(a,b)),
                thick_ge_half=sum(v>=.5 for v in b) if k=='bridge_recall' else ''))
    with open('summary.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');out.writeheader();out.writerows(rows)
    print(len(allpairs),'test inputs,',len(clear),'clear, all paired counts checked')
if __name__=='__main__':main()
