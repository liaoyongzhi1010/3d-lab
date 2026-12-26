"""Post-hoc counts inside inspection rectangles. Never imported by inference."""
from PIL import Image
from pathlib import Path
import csv, json, struct, zipfile, io, statistics, sys
src=Path(sys.argv[1] if len(sys.argv)>1 else '../chapter47')/'raw'
regions=json.loads(Path('regions.json').read_text())
rows=[]
for i,views in [('N10',[1,5]),('X082',[2,5]),('N18',[1,5]),('H05',[1,5])]:
    d=Path('outputs')/i
    def mask(p):return Image.open(p).convert('RGBA').getchannel('A')
    t=Image.open(src/i/'gt-mask.png').convert('L')
    masks=[mask(p) for p in [src/i/'raw.png',d/'O_d.png',d/'R_d.png']]
    if not (d/'risk.npz').is_file():
        gate=json.loads((d/'gate_values.json').read_text())
    else:
        with zipfile.ZipFile(d/'risk.npz') as z:
            gate={}
            for k in 'GU':
                content=z.read(k+'.npy')
                assert content[:8]==b'\x93NUMPY\x01\x00' and b'<f4' in content[:120]
                gate[k]=struct.unpack('<9600f',content[10+int.from_bytes(content[8:10],'little'):])
        (d/'gate_values.json').write_text(json.dumps(gate)+'\n')
    for j in range(6):
        assert abs(sum(gate['G'][1600*j:1600*(j+1)])-sum(gate['U'][1600*j:1600*(j+1)]))<.002
    for v in views:
        j=v-1
        left,top,w,h=regions[i][str(v)]
        pts=[(x+320*(j%2),y+320*(j//2),j*1600+(y//8)*40+x//8) for y in range(top,top+h) for x in range(left,left+w)]
        fg=[(x,y,b) for x,y,b in pts if masks[0].getpixel((x,y))>127]
        fp=[p for p in fg if not t.getpixel(p[:2])]
        tp=[p for p in fg if t.getpixel(p[:2])]
        row=dict(id=i,view=v,x=left,y=top,w=w,h=h)
        for a,m in zip('FOR',masks):
            row[a+'_false_fg']=sum(m.getpixel((x,y))>127 and not t.getpixel((x,y)) for x,y,b in pts)
            row[a+'_false_bg']=sum(m.getpixel((x,y))<=127 and t.getpixel((x,y))>0 for x,y,b in pts)
        for key in 'GU':
            for typ,l in [('false_fg',fp),('correct_fg',tp)]:
                row[key+'_'+typ+'_mean']=statistics.mean(gate[key][b] for x,y,b in l) if l else ''
        rows.append(row)
with open('roi.csv','w',newline='') as h:
    w=csv.DictWriter(h,rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
