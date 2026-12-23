"""Render single source images of simple diagnostic objects with visible repeating parts.
This file produces no targets and does not touch any model output."""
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
def render(item):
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
    scene=o3.t.geometry.RaycastingScene(nthreads=2)
    colors=[]
    for mesh,color in items:
        mesh.apply_transform(tm.transformations.rotation_matrix(math.radians(az),[0,0,1]))
        scene.add_triangles(o3.core.Tensor(np.asarray(mesh.vertices,'f')),o3.core.Tensor(np.asarray(mesh.faces,'uint32')))
        colors.append(color)
    y,x=np.mgrid[:640,:640].astype('f')+.5
    f=320/np.tan(np.deg2rad(47.1/2))
    rays=np.stack([np.zeros_like(y)+2,y*0,y*0,-np.ones_like(y),(x-320)/f,(320-y)/f],-1)
    a=scene.cast_rays(o3.core.Tensor(rays.astype('f')),nthreads=2)
    m=np.isfinite(a['t_hit'].numpy());normal=a['primitive_normals'].numpy()[m]
    shade=.69+.29*np.maximum(0,normal@np.array([.5,-.38,.77]))
    out=np.zeros((640,640,4),'uint8')
    out[m,:3]=np.clip(np.array(colors)[a['geometry_ids'].numpy()[m]]*shade[:,None],0,255)
    out[m,3]=255
    return Image.fromarray(out)
if __name__=='__main__':
    for i,spec in enumerate(specs,1):
        if len(sys.argv)>1 and i<int(sys.argv[1]):continue
        d=root/('N%02d'%i);d.mkdir(parents=True,exist_ok=True)
        im=render(spec);im.save(d/'input.png')
        fg=im.crop(im.getchannel('A').getbbox())
        n=round(max(fg.size)/.65)
        ref=Image.new('RGBA',(n,n));ref.paste(fg,((n-fg.width)//2,(n-fg.height)//2))
        ref.save(d/'reference.png')
        (d/'input.json').write_text(json.dumps({'id':d.name,'shape':spec,'source_only':True}))
    print('inputs',len(specs))
