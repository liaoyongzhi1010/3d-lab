"""Small, single-image Zero123++ screen. Read scans only to render the source and evaluation views."""
from suite import LAB,DATA,ROOT,jobs,cameras
from PIL import Image, ImageDraw
from pathlib import Path
import sys,numpy as np
SPLIT='tracks3'
D=ROOT/'report/parts-v3'
D.mkdir(exist_ok=True,parents=True)
# GSO scan, rotation about up axis, degrees. Scan rotations applied before rendering.
GSO=[('3D_Dollhouse_TablePurple',35),('Breyer_Horse_Of_The_Year_2015',-33),
     ('SCHOOL_BUS',30),('FIRE_TRUCK',-40),('Granimals_20_Wooden_ABC_Blocks_Wagon',40),
     ('SORTING_TRAIN',30),('Elephant',-38),('FIRE_ENGINE',50),('SIT_N_WALK_PUPPY',30),
     ('Great_Dinos_Triceratops_Toy',37)]
def send(i,im):
    path=DATA/SPLIT/('%02d'%i)
    obj=ROOT/SPLIT/path.name
    path.mkdir(exist_ok=True,parents=True)
    obj.mkdir(exist_ok=True,parents=True)
    im.save(path/'input.png')
    fg=im.crop(im.getchannel('A').getbbox())
    k=round(max(fg.size)/.65)
    ref=Image.new('RGBA',(k,k))
    ref.paste(fg,((k-fg.width)//2,(k-fg.height)//2))
    ref.save(obj/'reference.png')
    return path

def views(i,seed=42,arm='A'):
    path=ROOT/SPLIT/('%02d'%i)
    x=np.asarray(Image.open(path/arm/str(seed)/'views.png').convert('RGB'))
    return x.reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)

def render(i):
    from render_gso import load_mesh,render as cast
    name,ang=GSO[i]
    src=LAB/'datasets/gso'/name
    data=load_mesh(src/'model.obj')
    tex=np.asarray(Image.open(src/'texture.png').convert('RGB'))
    a=np.deg2rad(ang)
    M=np.eye(4,dtype='f')
    M[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
    E,K=cameras()
    src=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]],dtype='f')
    gt=[]
    for j,(e,k) in enumerate(zip([src,*E],[K[0],*K])):
        k=k.copy()
        if j==0:k[:2]*=2
        z,m,uv,*_=cast(data,e@M,k,320 if j else 640)
        rgb=np.zeros(m.shape+(4,),np.uint8)
        ij=(np.clip(uv,0,1)*(np.array(tex.shape[1::-1])-1)).round().astype(int)
        rgb[m,:3]=tex[tex.shape[0]-1-ij[:,1],ij[:,0]]
        rgb[m,3]=255
        if j==0:
            path=send(i,Image.fromarray(rgb))
        else:
            rgb[~m,:3]=127
            gt.append(rgb[:,:,:3])
    np.save(path/'eval_rgb.npy',np.stack(gt))
    print('ready',i,name,flush=True)

def board(ids,name,seed=42,h=170,gt=False):
    rows=[]
    for i in ids:
        obj=ROOT/SPLIT/('%02d'%i)
        if not (obj/'A'/str(seed)/'generate.json').exists():continue
        ref=Image.open(obj/'reference.png')
        bg=Image.new('RGB',ref.size,(127,)*3)
        bg.paste(ref,mask=ref.getchannel('A'))
        rows.append((str(i),bg,views(i,seed)))
        if gt:rows.append(('GT',bg,np.load(DATA/SPLIT/obj.name/'eval_rgb.npy')))
    if not rows:return
    res=Image.new('RGB',(7*h,len(rows)*h+19),'white')
    dr=ImageDraw.Draw(res)
    for j in range(7):dr.text((h*j+h//2-12,2),'Input' if j==0 else 'V%d'%j,fill='black')
    for k,(n,ref,x) in enumerate(rows):
        for j,im in enumerate([ref]+[Image.fromarray(z) for z in x]):
            res.paste(im.resize((h-2,h-2),Image.Resampling.LANCZOS),(j*h,k*h+19))
        dr.text((3,k*h+22),n,fill='white',stroke_width=1,stroke_fill='black')
    res.save(D/name,quality=95,subsampling=0)
if __name__=='__main__':
    op,lo,hi=sys.argv[1:4]
    ids=range(int(lo),int(hi))
    seed=int(sys.argv[4]) if len(sys.argv)>4 else 42
    if op=='assets':
        for i in ids:render(i)
    if op=='gen':
        from repair_trace import trace
        for a in jobs(SPLIT,['A']):
            if a.seed==seed and int(a.out.name) in ids:
                trace(a)
                board(ids,'screen-%s-%d.jpg'%(lo,seed),seed)
    if op=='show':board(ids,sys.argv[5],seed,int(sys.argv[6]),True)
