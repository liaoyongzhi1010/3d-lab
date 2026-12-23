"""Countable structures for a single-image baseline stress test. No control signal."""
import sys, numpy as np
from suite import DATA, ROOT, jobs, record, synth
from track_screen import board,read
SPLIT='visible31'
F=ROOT/'report'/SPLIT
F.mkdir(exist_ok=True,parents=True)
def shapes(i):
    import trimesh as tm
    items=[]
    red,blue,yellow,wood,white=(231,52,44),(22,93,202),(243,172,37),(208,151,94),(246,240,222)
    def add(m,xyz,c,k=0):
        m.apply_translation(xyz)
        items.append((m,c,k))
    def box(s,p,c,k=0):add(tm.creation.box(s),p,c,k)
    def peg(r,h,p,c,k):add(tm.creation.cylinder(r,h,sections=48),p,c,k)
    if i<96:
        kind,j=divmod(i-80,4)
        n=[4,5,3,6][j]
        angle=0
    elif i<112:
        kind,n,angle=[(k,n,a) for k in (0,3,2,1) for n,a in [(5,56),(7,40),(6,62),(8,27)]][i-96]
    else:
        kind,n,angle=[(k,n,a) for k in (0,3,2) for n,a in [(4,78),(5,75),(6,79),(7,73)]][i-112]
    if kind==0:
        box([.34,1,.10],[0,0,-.21],wood)
        for k,y in enumerate(np.linspace(-.39,.39,n),1):
            peg(.235/n,.38,[0,y,.025],blue,k)
            add(tm.creation.icosphere(subdivisions=3,radius=.337/n),[0,y,.225],red,k)
    if kind==1:
        box([.32,1,.112],[0,0,-.16],yellow)
        box([.34,1.02,.05],[0,0,.172],red)
        for y in (-.472,.472):
            box([.32,.056,.26],[0,y,.03],yellow)
        for k,y in enumerate(np.linspace(-.444,.444,n+1)[1:-1],1):
            box([.319,.042,.26],[0,y,.03],yellow,k)
        for y in (-.32,.32):
            for x in (-.16,.16):
                m=tm.creation.cylinder(.093,.047,sections=60)
                m.apply_transform(tm.transformations.rotation_matrix(np.pi/2,[0,1,0]))
                add(m,[x,y,-.217],blue)
    if kind==2:
        for y in (-.22,.22):
            box([.09,.068,1],[0,y,0],blue)
        for k,z in enumerate(np.linspace(-.38,.38,n),1):
            box([.078,.41,.058],[0,0,z],yellow,k)
    if kind==3:
        box([.42,.9,.095],[0,0,-.05],wood)
        box([.08,.9,.085],[-.17,0,.37],red)
        for k,y in enumerate(np.linspace(-.402,.402,n),1):
            box([.064,.066,.36],[-.17,y,.167],red,k)
        for y in (-.39,.39):
            for x in (-.16,.16):
                box([.074,.075,.31],[x,y,-.216],blue)
    if angle:
        for mesh,_,_ in items:
            mesh.apply_transform(tm.transformations.rotation_matrix(np.deg2rad(angle),[0,0,1]))
    assert items
    return items
def assets():
    import track_base,track_objects
    track_base.SPLIT=SPLIT
    track_objects.parts=shapes
    for i in range(80,124):
        if not (DATA/SPLIT/str(i)/'eval_id.npy').exists():track_objects.render(i)
def overview(seed):
    rows=[]
    for i in range(80,124):
        if (ROOT/SPLIT/str(i)/'A'/str(seed)/'generate.json').exists():
            _,imgs=read(i,SPLIT,str(i),seed)
            rows.append((str(i),imgs))
    for k in range(0,len(rows),16):board(rows[k:k+16],144).save(F/f'screen-{seed}-{k}.jpg',quality=96,subsampling=0)
def generate(seed):
    import torch
    assert 'A6000' in torch.cuda.get_device_name()
    for a in jobs(SPLIT,['A']):
        if a.seed==seed:
            record(a,'generate',synth)
            overview(seed)
if __name__=='__main__':
    if sys.argv[1]=='assets':assets()
    else:generate(int(sys.argv[1]))
