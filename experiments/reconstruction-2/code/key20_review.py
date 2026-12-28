"""QA of all cases, using stored renders at original aspect ratio."""
from key20_fresh import sel,base,R
from PIL import Image,ImageDraw,ImageFont
import json
if __name__=='__main__':
    q=json.loads((base/'decision.json').read_text())
    for split in ['dev','structure','review','extra']:
        ids=q[split if split!='extra' else 'structure']
        for start in range(0,len(ids),5):
            cohort=ids[start:start+5]
            page=Image.new('RGB',(5*320,28+len(cohort)*202),'white')
            pen=ImageDraw.Draw(page)
            for j,g in enumerate(['W','Ours','Key','Rail','GT']):
                pen.text((j*320+4,1),g,fill='black',font=ImageFont.truetype(str(R/'cache/priqa/sc.ttf'),18))
                for n,k in enumerate(cohort):
                    folder=base/k
                    if split=='extra':folder=folder/'second'
                    fn=folder/(g+'.png')
                    if g=='GT' and split=='review':fn=R/'results/single15/review'/k/'GT.png'
                    page.paste(Image.open(fn).convert('RGB').resize((320,200),Image.Resampling.LANCZOS),(j*320,28+n*202))
            page.save(base/f'check_{split}_{start}.jpg',quality=94)

