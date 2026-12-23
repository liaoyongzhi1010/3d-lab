"""Reuse only unguided 3-legged stool outputs and held-out reference views."""
import csv
import numpy as np
from PIL import Image
from track_screen import read, DATA, D
def run():
    rows=[]
    for seed in (42,123,2026,314,2718):
        row,imgs=read(10,'tracks3','10',seed)
        rows.append(row)
        gt=np.load(DATA/'tracks3/10/eval_rgb.npy')
        out=Image.new('RGB',(2240,640))
        for j,v in enumerate(imgs+[imgs[0]]+[Image.fromarray(x) for x in gt]):
            out.paste(v.resize((320,)*2,Image.Resampling.LANCZOS),((j%7)*320,(j//7)*320))
        out.save(D/f'check-S10-{seed}.jpg',quality=97,subsampling=0)
    with (D/'stool.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':run()
