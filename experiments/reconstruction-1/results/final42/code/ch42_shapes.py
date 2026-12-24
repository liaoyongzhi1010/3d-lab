"""Synthetic inputs, with matching evaluation-only targets."""
from pathlib import Path
import math,sys,os,json
import numpy as np
import open3d as o3
import trimesh as tm
from PIL import Image
root=Path(os.environ['LAB'])/'results/pilot-v1/report/check01/new'
# Explicit fixed design, no target renders
specs=[('rack',5,71),('fork',4,57),('lamp',4,42),('bench',5,72),('comb',6,55),
       ('rack',4,66),('bench',4,63),('fork',5,69),('stool',3,12),('lamp',5,69),
       ('bench',6,67),('rack',6,55),('comb',5,70),('stool',5,31),('fork',3,65),
       ('lamp',3,66),('rack',7,64),('bench',7,59),('comb',4,65),('stool',4,14)]
specs += [('bench',4,78),('lamp',5,81),('rack',5,83),('fork',5,76),('bench',5,80),('lamp',4,77),('rack',6,80),('fork',6,80),('bench',4,82),('lamp',6,82),('bench',6,81),('rack',5,76),('bench',5,77),('lamp',4,84),('fork',4,83),('bench',6,74)]
def scene_of(item,without_arm=False):
    kind,n,az=item
    items=[]
    navy,cream,red,metal,wood,teal=(46,70,96),(255,223,131),(214,65,42),(160,169,182),(195,132,64),(33,158,143)
    def add(m,c):items.append((m,c))
    def box(p,v,c):add(tm.creation.box(v).apply_translation(p),c)
    def rod(a,b,r,c):add(tm.creation.cylinder(r,segment=[a,b],sections=40),c)
    def ball(p,r,c):add(tm.creation.icosphere(subdivisions=3,radius=r).apply_translation(p),c)
    Y=np.linspace(-.405,.405,n)
    if kind=='rack':
        box([0,0,-.23],[.30,1,.09],wood)
        for y in Y:
            rod([0,y,-.2],[0,y,.19],min(.048,.25/n),teal)
            ball([0,y,.195],min(.081,.364/n),red)
    if kind=='fork':
        rod([0,0,-.51],[0,0,.04],.046,wood)
        box([0,0,.015],[.08,.68,.09],metal)
        for y in Y*.765:
            rod([0,y,.03],[0,y,.456],.029,metal)
            ball([0,y,.456],.03,metal)
    if kind=='comb':
        box([0,0,-.21],[.12,1,.14],navy)
        for y in Y:
            box([0,y,.025],[.11,.49/n,.40],teal)
            box([0,y,.226],[.11,.49/n,.063],cream)
    if kind=='lamp':
        rod([0,0,-.42],[0,0,-.37],.19,navy)
        rod([0,0,-.37],[0,0,.02],.038,navy)
        rod([0,-.43,0],[0,.43,0],.033,navy)
        for y in Y:
            rod([0,y,0],[0,y,.20],.026,navy)
            rod([0,y,.17],[0,y,.23],.062,red)
            ball([0,y,.29],min(.089,.39/n),cream)
    if kind=='bench':
        box([0,0,-.063],[.52,.99,.09],wood)
        for x in [-.205,.205]:
            for y in [-.43,.43]:box([x,y,-.276],[.07,.07,.35],navy)
        box([-.21,0,.395],[.085,.975,.084],teal)
        for y in Y:box([-.21,y,.17],[.066,.38/n,.4],teal)
    if kind=='stool':
        rod([0,0,.14],[0,0,.24],.455,wood)
        rod([0,0,.11],[0,0,.15],.33,navy)
        for a in np.arange(n)*2*np.pi/n:
            u=np.array([np.cos(a),np.sin(a),0])
            rod(.26*u+[0,0,.13],.385*u+[0,0,-.36],.039,teal)

    def limb(pts,r,col):
        for p in pts:ball(p,r,col)
        for a,b in zip(pts,pts[1:]):rod(a,b,r,col)
    if kind in ('wave','robot','reach','salute'):
        box([0,0,-.08],[.25,.30,.34],teal)
        for sign in [-1,1]:
            limb([[0,.09*sign,-.21],[0,.12*sign,-.395]],.055,navy)
            box([.038,.12*sign,-.427],[.22,.127,.082],navy)
        if kind!='robot':ball([0,0,.228],.175,cream)
        else:box([0,0,.235],[.255,.337,.26],cream)
        for sign in [-1,1]:ball([.145,.066*sign,.249],.032,navy)
        limb([[0,-.151,.015],[0,-.246,-.06],[.01,-.257,-.18]],.046,red)
        ball([.01,-.257,-.20],.062,cream)
        arm_start=len(items)
        if kind=='reach':
            limb([[0,.151,.015],[.025,.343,.056],[.040,.49,.12]],.05,red)
            ball([.04,.502,.129],.074,cream)
        elif kind=='salute':
            limb([[0,.151,.015],[.01,.322,.021],[.01,.435,.402]],.05,red)
            ball([.01,.435,.419],.077,cream)
        else:
            limb([[0,.151,.015],[.006,.32,.078],[.01,.35,.312]],.048,red)
            ball([.01,.35,.342],.071,cream)
        if without_arm:items=items[:arm_start]
    if kind=='tree':
        rod([0,0,-.45],[0,0,-.37],.27,wood)
        limb([[0,0,-.36],[0,0,.37]],.085,teal)
        limb([[0,0,-.15],[0,.27,-.15],[0,.27,.12]],.065,teal)
        ball([0,.27,.12],.086,red)
        ball([0,0,.37],.09,red)
    if kind=='pup':
        limb([[0,-.165,.015],[0,.138,.015]],.136,wood)
        ball([0,-.245,.16],.148,wood);ball([0,-.363,.137],.083,cream)
        ball([0,-.44,.157],.033,navy)
        for j in (-1,1):
            ball([.088*j,-.339,.218],.025,navy)
            limb([[.104*j,-.21,.284],[.116*j,-.205,.186]],.048,navy)
            for y in (-.178,.144):limb([[.079*j,y,-.015],[.092*j,y,-.258]],.048,wood)
        limb([[0,.194,.041],[0,.346,.132],[0,.372,.316]],.041,wood)
        ball([0,.372,.319],.051,cream)
    scene=o3.t.geometry.RaycastingScene(nthreads=2)
    colors=[]
    for mesh,color in items:
        mesh.apply_transform(tm.transformations.rotation_matrix(math.radians(az),[0,0,1]))
        scene.add_triangles(o3.core.Tensor(np.asarray(mesh.vertices,'f')),o3.core.Tensor(np.asarray(mesh.faces,'uint32')))
        colors.append(color)

    return scene,np.asarray(colors)
from mv41_base import D,read,sha,dump,pack
from pipeline import cameras
def cast(scene,colors,E,K,n):
    y,x=np.mgrid[:n,:n].astype('f')+.5
    direction=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)@E[:3,:3]
    o=-(E[:3,:3].T@E[:3,3])
    rays=np.concatenate([np.broadcast_to(o,direction.shape),direction],-1)
    a=scene.cast_rays(o3.core.Tensor(rays.astype('f')),nthreads=2)
    z=a['t_hit'].numpy();m=np.isfinite(z);normal=a['primitive_normals'].numpy()[m]
    shade=.69+.29*np.maximum(0,normal@np.array([.5,-.38,.77]))
    out=np.zeros((n,n,4),'uint8')
    out[m,:3]=np.clip(colors[a['geometry_ids'].numpy()[m]]*shade[:,None],0,255)
    out[m,3]=255
    return out,np.where(m,z,0)
SETS=[('wave',1,20),('pup',1,18),('tree',1,26),('robot',1,45),('wave',1,63),('tree',1,61),('pup',1,54),('wave',1,-36),('pup',1,-38),('tree',1,-52),('robot',1,-22),('wave',1,4)]
SETS.extend([('salute',1,66),('reach',1,66),('salute',1,74),('reach',1,72),('salute',1,53),('reach',1,59),('salute',1,-71),('reach',1,-70)])
def make(c):
    d=D/c;d.mkdir(exist_ok=True)
    shape=SETS[int(c[1:])-1] if c[0]=='H' else specs[int(c[1:])-1]
    sc,co=scene_of(shape)
    E=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]],dtype='f')
    source,_=cast(sc,co,E,cameras(size=640)[1][0],640)
    if c[0]=='H':
        im=Image.fromarray(source);im.save(d/'input.png')
        fg=im.crop(im.getchannel('A').getbbox());n=round(max(fg.size)/.65)
        ref=Image.new('RGBA',(n,n));ref.paste(fg,((n-fg.width)//2,(n-fg.height)//2));ref.save(d/'reference.png')
        dump(d/'source.json',dict(ID=c,split='procedural',object=shape[0],shape=shape,input_sha=sha(d/'input.png'),reference_sha=sha(d/'reference.png'),seed=42))
    assert np.array_equal(source,np.array(Image.open(d/'input.png'))),c
    views=[];zs=[]
    for e,k in zip(*cameras()):
        t,z=cast(sc,co,e,k,320);zs.append(z);views.append(np.where(t[...,3:]!=0,t[...,:3],127).astype('uint8'))
    pack(views).save(d/'GT.png')
    np.savez_compressed(d/'truth.npz',depth=np.stack(zs),mask=np.stack(zs)>0)
    dump(d/'GT.json',dict(object=c,shape=shape,origin='procedural, source pixel match',rgb=sha(d/'GT.png')))
    print('render',c,shape,flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]:make(c)
