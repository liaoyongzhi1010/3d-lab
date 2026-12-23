"""Four controlled support objects; geometry, part IDs and reference renders are held out from inference."""
import numpy as np
import trimesh as tm
from track_objects import BLUE,GOLD,IVORY,RED
def build(i):
    shape=[]
    def add(m,p,col,k=0):
        m.apply_translation(p)
        shape.append((m,col,k))
    def cyl(r,h,p,c):add(tm.creation.cylinder(r,h,sections=72),p,c)
    def bar(x,y,r,c,k=0):add(tm.creation.cylinder(r,segment=[x,y],sections=48),[0,0,0],c,k)
    n,phase,a,b,z0,z1,r=[(3,18,.25,.32,.025,-.465,.036),(4,26,.248,.34,.05,-.432,.041),
        (3,-13,.226,.329,.024,-.40,.04),(3,48,.316,.385,.18,-.30,.032)][i-34]
    if i in [34,35]:
        cyl(.377,.081,[0,0,z0+.044],GOLD)
        cyl(.326,.034,[0,0,z0+.007],(164,68,34))
        for y in np.linspace(-.236,.236,4 if i==34 else 5):
            bar([-.265,y,z0+.072],[-.311,y,.453],.023,(183,92,38))
        add(tm.creation.box([.092,.622,.096]),[-.311,0,.452],GOLD)
    if i==36:
        cyl(.31,.06,[0,0,.051],(116,65,31))
        cyl(.344,.266,[0,0,.19],(215,91,47))
        cyl(.39,.068,[0,0,.334],(245,145,58))
        cyl(.32,.018,[0,0,.368],(63,41,24))
    if i==37:
        cyl(.505,.068,[0,0,.21],(221,96,48))
        cyl(.36,.051,[0,0,.169],IVORY)
    for k,ang in enumerate(np.deg2rad(phase)+np.arange(n)*2*np.pi/n):
        u=np.array([np.cos(ang),np.sin(ang),0])
        x,y=a*u+[0,0,z0+.016],b*u+[0,0,z1]
        bar(x,y,r,BLUE,k+1)
        add(tm.creation.icosphere(subdivisions=3,radius=r),y,BLUE,k+1)
    return shape
