"""Offline image-acquisition check only, after fitting and protocol locking."""
from freq_review import rows,rep
import final_tracks as ft
from PIL import Image, ImageDraw,ImageFont
font=ImageFont.truetype(str(ft.root/'envs/flash/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'),19)
ft.f.active=lambda:[r['n'] for r in rows()]
def contact(k,r,e):
    i=r['frame']
    indices=[i-8,i-4,i,i+2]
    valid=[q for q in indices if 0<=q<len(e['images'])]
    strip=Image.new('RGB',(4*338,242),'white')
    pen=ImageDraw.Draw(strip)
    for m,q in enumerate(indices):
        if q not in valid:continue
        pic=ft.f.p.frame(e,q)
        if q==i:assert Image.open(rep/k/'GT.png').convert('RGB').tobytes()==pic.tobytes()
        strip.paste(pic.resize((336,210),Image.Resampling.LANCZOS),(338*m,30))
        pen.text((338*m+4,2),f"{list(map(int,(ft.reports/'chosen.txt').read_text().split())).index(r['n'])+1:02}   frame {q}"+("   GT" if i==q else ""),font=font,fill="#006964")
    return strip
items={}
for n,k,j,e in ft.f.entries():
    r=next(r for r in rows() if r['scene']==k)
    items[n]=contact(k,r,e)
assert len(items)==9
for panel in range(3):
    out=Image.new('RGB',(4*338,3*242),'white')
    for j,n in enumerate(sorted(items)[panel*3:panel*3+3]):out.paste(items[n],(0,242*j))
    out.save(rep/f'reference_check{panel+1}.jpg',quality=95)
