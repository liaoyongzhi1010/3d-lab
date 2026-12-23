"""Diagnostic toys with known separate parts and visibility. No models consume the labels."""
import numpy as np,sys
import open3d as o3
import trimesh as tm
from track_base import cameras,send,Image
BLUE=(28,112,232)
RED=(229,50,35)
GOLD=(251,184,43)
IVORY=(240,230,216)
WINDOW=(38,65,82)
def parts(i):
    if i>=34:
        from track_furniture import build
        return build(i)
    if i>=22:
        j,ang=[(14,32),(15,32),(18,32),(19,32),(16,-28),(20,-28),
               (14,63),(15,63),(18,63),(19,63),(16,-55),(20,-55)][i-22]
        rotated=parts(j)
        for obj,_,_ in rotated:
            obj.apply_transform(tm.transformations.rotation_matrix(np.deg2rad(ang),[0,0,1]))
        return rotated
    shape=[]
    def add(obj,p,col,k=0):
        obj.apply_translation(p)
        shape.append((obj,col,k))
    def cub(size,p,c,k=0):
        add(tm.creation.box(size),p,c,k)
    def cyl(r,h,p,c,k=0,side=False):
        t=tm.creation.cylinder(r,h,sections=72)
        if side:t.apply_transform(tm.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        add(t,p,c,k)
    if i<14:
        n=[3,5,4,6][i-10]
        cyl(.477,.097,[0,0,.235],GOLD)
        cyl(.38,.05,[0,0,.17],RED)
        a0=np.deg2rad([16,9,26,12][i-10])
        for k,a in enumerate(a0+np.arange(n)*2*np.pi/n):
            p=np.array([np.cos(a),np.sin(a),0.])
            stick=tm.creation.cylinder(.044,segment=[.281*p+[0,0,.165],.379*p+[0,0,-.348]],sections=48)
            add(stick,[0,0,0],BLUE,k+1)
            add(tm.creation.icosphere(subdivisions=3,radius=.046),.379*p+[0,0,-.348],BLUE,k+1)
    else:
        axle=[[-.325,0,.325],[-.364,-.136,.135,.364],[-.338,.060,.314],[-.33,.33],
              np.linspace(-.39,.39,5),np.linspace(-.41,.41,6),
              [-.38,-.19,.04,.29,.435],[-.41,-.24,-.08,.12,.28,.44]][i-14]
        rad=[.099]*4+[.077,.062,.065,.061]
        rr=rad[i-14]
        cub([.33,.985,.102],[0,0,-.100],GOLD)
        cub([.312,.65,.263],[0,.161,.082],BLUE)
        cub([.305,.304,.179],[0,-.329,.036],GOLD)
        cub([.288,.218,.116],[0,-.302,.165],WINDOW)
        cub([.32,.262,.032],[0,-.307,.231],GOLD)
        for l,x in enumerate([-.177,.177]):
            for k,y in enumerate(axle):
                j=1+l*len(axle)+k
                cyl(rr,.070,[x,y,-.159],RED,j,True)
                cyl(.040 if i<18 else rr*.42,.078,[x,y,-.159],IVORY,j,True)
    return shape
def render(i):
    scene=o3.t.geometry.RaycastingScene(nthreads=2)
    colors,ids=[],[]
    for mesh,col,k in parts(i):
        scene.add_triangles(o3.core.Tensor(np.asarray(mesh.vertices,'f')),o3.core.Tensor(np.asarray(mesh.faces,'uint32')))
        colors.append(col)
        ids.append(k)
    E,K=cameras()
    src=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1]],dtype='f')
    gt,labels=[],[]
    for n,(e,k) in enumerate(zip([src,*E],[K[0],*K])):
        h=640 if n==0 else 320
        k=k.copy()
        k[:2]*=h/320
        y,x=np.mgrid[:h,:h].astype('f')+.5
        q=np.stack([(x-h/2)/k[0,0],(y-h/2)/k[1,1],np.ones_like(x)],-1)@e[:3,:3]
        origin=-(e[:3,:3].T@e[:3,3])
        hits=scene.cast_rays(o3.core.Tensor(np.concatenate([np.broadcast_to(origin,q.shape),q],-1)),nthreads=2)
        keep=np.isfinite(hits['t_hit'].numpy())
        obj=hits['geometry_ids'].numpy()[keep]
        normals=hits['primitive_normals'].numpy()[keep]
        shade=.72+.28*np.maximum(0,normals@np.array([.5,-.4,.76]))
        rgb=np.full((h,h,4),127,np.uint8)
        rgb[:,:,3]=255*keep
        rgb[keep,:3]=np.clip(np.array(colors)[obj]*shade[:,None],0,255)
        if not n:
            path=send(i,Image.fromarray(rgb))
        else:
            lab=np.zeros((h,h),np.uint8)
            lab[keep]=np.array(ids)[obj]
            labels.append(lab)
            gt.append(rgb[:,:,:3])
    np.save(path/'eval_rgb.npy',gt)
    np.save(path/'eval_id.npy',labels)
    print('render',i,flush=True)
if __name__=='__main__':
    for i in range(int(sys.argv[1]),int(sys.argv[2])):render(i)
