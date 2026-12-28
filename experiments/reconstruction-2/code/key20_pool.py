"""Shortlist by camera movement and source image. No target image opened."""
import torch,json,sys,os,numpy as np,gzip,pickle,io
from PIL import Image,ImageDraw,ImageFont
import prepare as p
base=p.root/'results/key20/candidates'
base.mkdir(exist_ok=True,parents=True)
def entries():
    for h in range(11):
        for e in torch.load(p.data/f'test{h}.torch',weights_only=True,map_location='cpu'):yield h,e
def select():
    meta=pickle.load(gzip.open(p.data/'test.pickle.gz'))
    already=set(q.parent.name for q in (p.data/'evaluation').rglob('*.png'))
    already.update(q.parent.name for q in (p.root/'results').glob('*/*/A.json'))
    already.update(q.parent.name for q in (p.root/'results/widthpad').glob('*/ready.json'))
    used={e['url'] for h,e in entries() if e['key'] in already}
    keep=[]
    imgs=[]
    for h,e in entries():
        k=e['key']
        if k not in meta or e['url'] in used:continue
        m=meta[k]
        N=min(len(e['images']),len(m['poses']))
        if N<3 or not np.array_equal(e['timestamps'][:N].numpy(),m['timestamps'][:N]):continue
        p.ids=range(N)
        E,T,K=p.camera(m)
        if not 190<K[0,0,0]<700:continue
        deg=np.degrees(np.arccos(np.clip((T[:,:3,:3].trace(axis1=1,axis2=2)-1)/2,-1,1)))
        choices=[j for j in range(2,N) if abs(deg[j]-20)<=.5 and np.abs(np.diff(deg[:j+1])).sum()<29]
        if not choices:continue
        i=min(choices,key=lambda j:abs(deg[j]-20))
        used.add(e['url'])
        keep.append(dict(shard=h,scene=k,frame=i,angle=float(deg[i]),timestamp=int(m['timestamps'][i])))
        imgs.append(Image.open(io.BytesIO(e['images'][0].numpy().tobytes())).convert('RGB'))
    print(len(imgs))
    (base/'options.json').write_text(json.dumps(keep,indent=1))
    for first in range(0,len(imgs),24):
        images=imgs[first:first+24]
        grid=Image.new('RGB',(264*4,178*((len(images)+3)//4)),'white')
        pen=ImageDraw.Draw(grid)
        for j,im in enumerate(images):
            x,y=j%4*264,j//4*178
            grid.paste(im.resize((260,146)),(x,y))
            pen.text((x+3,y+148),str(j+first)+'    '+keep[j+first]['scene'][:6],font=ImageFont.truetype('cache/priqa/sc.ttf',17),fill='black')
        grid.save(base/f'candidate{first}.jpg',quality=92)
if __name__=='__main__':select()
