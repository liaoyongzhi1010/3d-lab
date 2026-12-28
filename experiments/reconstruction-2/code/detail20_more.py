"""Screen independent sources using camera metadata and only one RGB per shot."""
import torch,io,pickle,gzip,json
from PIL import Image, ImageDraw,ImageFont
import numpy as np
import prepare as p
def entries():
    for h in range(35,60):
        fn=p.data/f'test{h}.torch'
        if fn.exists():
            for e in torch.load(fn,weights_only=True,map_location='cpu'):yield h,e
base=p.root/'results/detail20'/'shelves'
base.mkdir(exist_ok=True)
def pool():
    known={f.parent.name for f in (p.data/'evaluation').rglob('*.png')}
    known.update(f.parent.name for f in (p.root/'results').glob('*/*/A.json'))
    known.update(f.parent.name for f in (p.root/'results/widthpad').glob('*/ready.json'))
    prev={i['scene'] for i in json.loads((p.root/'results/key20/candidates/options.json').read_text())}
    meta=pickle.load(gzip.open(p.data/'test.pickle.gz'))
    used={e['url'] for h in range(35) if (p.data/f'test{h}.torch').exists() for e in torch.load(p.data/f'test{h}.torch',weights_only=True,map_location='cpu')}
    cand={}
    for h,e in entries():
        k=e['key']
        if h<35 or k not in meta or e['url'] in used:continue
        m=meta[k];N=min(len(m['poses']),len(e['images']))
        if N<4 or not np.array_equal(m['timestamps'][:N],e['timestamps'][:N].numpy()):continue
        p.ids=range(N)
        E,T,K=p.camera(m)
        if not 190<K[0,0,0]<700:continue
        for start in ([0] if k in prev else [0,N-1,N//4,3*N//4,N//2]):
            R=E[:,:3,:3]@E[start,:3,:3].T
            ang=np.degrees(np.arccos(np.clip((R.trace(axis1=1,axis2=2)-1)/2,-1,1)))
            seq=[j for j in np.flatnonzero(abs(ang-20)<=.5) if abs(j-start)>3 and np.abs(np.diff(ang[min(j,start):max(j,start)+1])).sum()<31]
            if not seq:continue
            j=int(min(seq,key=lambda j:abs(ang[j]-20)))
            priority=(k not in prev,start!=0,abs(ang[j]-20))
            if e['url'] in cand and priority>=cand[e['url']][0]:continue
            row=dict(scene=k,shard=h,start=start,target=j,angle=float(ang[j]),timestamp=int(m['timestamps'][j]))
            cand[e['url']]=(priority,row,e['images'][start].numpy().tobytes())
            break
    data=[]
    for n,(_,r,raw) in enumerate(cand.values()):
        if n%24==0:
            canvas=Image.new('RGB',(4*288,186*((min(24,len(cand)-n)+3)//4)),'white')
            pen=ImageDraw.Draw(canvas)
        x,y=n%4*288,n%24//4*186
        canvas.paste(Image.open(io.BytesIO(raw)).convert('RGB').resize((286,161)),(x,y))
        pen.text((x+3,y+161),str(n)+'  '+r['scene'][:6]+'  '+str(r['start']),fill='black',font=ImageFont.truetype('cache/priqa/sc.ttf',17))
        if n%24==23 or n+1==len(cand):canvas.save(base/f'pool{n//24}.jpg',quality=92)
        data.append(dict(r,n=n))
    print(len(data))
    (base/'pool.json').open('x').write(json.dumps(data,indent=2))
if __name__=='__main__':pool()
