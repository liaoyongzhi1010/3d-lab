"""Post hoc localization audit. GT masks and rectangles are never imported into the generator."""
import csv,json,statistics as st,struct,sys,zipfile,math
from pathlib import Path
from PIL import Image
old=Path(sys.argv[1]) if len(sys.argv)>1 else (Path('../chapter47') if Path('../chapter47').exists() else Path('../07-第三章实验总览与补充验证'))
def values(z,k):
    c=z.read(k+'.npy')
    assert c[:8]==b'\x93NUMPY\x01\x00' and b'<f4' in c[:100]
    b=c[10+int.from_bytes(c[8:10],'little'):]
    return struct.unpack('<%df'%(len(b)//4),b)
def write(f,rows):
    with open(f,'w',newline='') as h:
        w=csv.DictWriter(h,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def auc(vals,neg,pos):
    # pair probability with half credit for tied scores. Positive is false foreground.
    bins={}
    for v,a,b in zip(vals,neg,pos):
        if not a+b:continue
        pair=bins.setdefault(v,[0,0]);pair[0]+=a;pair[1]+=b
    below=wins=0
    for v,(a,b) in sorted(bins.items()):
        wins+=b*(below+.5*a);below+=a
    return wins/(sum(pos)*sum(neg)) if sum(pos)*sum(neg) else None
def weighted(q,w):return sum(a*b for a,b in zip(q,w))/sum(w) if sum(w) else None
regions=json.loads(Path('regions.json').read_text())
rows=[];means=[];visual={}
for d in sorted(Path('raw').iterdir()):
    if not (d/'maps.npz').exists():continue
    i=d.name;src=old/'raw'/i
    with zipfile.ZipFile(d/'maps.npz') as z:
        fg,conf,risk,eff=[values(z,k) for k in ['fg','conf','risk','effect']]
    assert len(fg)==len(conf)==9600 and len(risk)==len(eff)==38400
    m=Image.open(src/'raw.png').convert('RGBA').getchannel('A').tobytes()
    t=Image.open(src/'gt-mask.png').convert('L').tobytes()
    percase=[]
    for v in range(6):
        idx=v*1600;off=(v//2)*320*640+(v%2)*320
        a=fg[idx:idx+1600]
        def avg(x):return [sum(x[idx+b+9600*k]*w for k,w in enumerate([6,6,6,14]))/32 for b in range(1600)]
        rel=avg(eff);r=avg(risk);unc=[1.-q for q in conf[idx:idx+1600]]
        sc=[.75*(1.-q) for q in r]
        rect=regions.get(i,{}).get(str(v+1))
        for scope,(x0,y0,bw,bh) in [('full',[0,0,320,320])]+([('box',rect)] if rect else []):
            good=[0]*1600;bad=[0]*1600
            for y in range(y0,y0+bh):
                base=off+640*y
                for x in range(x0,x0+bw):
                    p=base+x
                    if m[p]>127:
                        (good if t[p] else bad)[y//8*40+x//8]+=1
            # Actual high-resolution multiplier, including unmodified cells.
            q=dict(id=i,v=v+1,area=scope,correct=sum(good),false_fg=sum(bad),
                   weight_correct=weighted(sc,good),weight_false=weighted(sc,bad),auc_effect=auc(rel,good,bad),
                   auc_uncertainty=auc(unc,good,bad),auc_gate=auc(r,good,bad))
            rows.append(q)
            if scope=='full':percase.append(q)
            if scope=='box' and (i,v+1) in [('N10',1),('N10',5),('X082',2),('X082',5)]:
                visual[i+str(v+1)]=dict(fg=a,unc=unc,rel=rel,risk=r)
    means.append(dict(id=i,**{k:st.mean(t[k] for t in percase if t[k] is not None) for k in list(percase[0])[5:]}))
assert len(means)==26
write('localization.csv',rows);write('map_means.csv',means)
Path('maps.json').write_text(json.dumps(visual,separators=(',',':'))+'\n')
for k in list(means[0])[1:]:print(k,st.mean(t[k] for t in means))
print('gate_auc_above_half',sum(x['auc_gate']>.5 for x in means))
print('gate_better_than_uncertainty',sum(x['auc_gate']>x['auc_uncertainty'] for x in means))
