"""Post-process a frozen clip using the input, geometry and synthetic neighbours only."""
from hq25_render import base,prev,rows,root,digest,json,sys,np,Image,time,Path
import cv2 as cv
from gate import temporal
from width_masks import project
from detail20_run import paths
import subprocess
cv.setNumThreads(3)
def center(file):
    return np.asarray(Image.open(file).convert('RGB').resize((512,320),Image.Resampling.LANCZOS,box=(51.2,0.,972.8,576.)),dtype='f')/255
def blur(x,s):return cv.GaussianBlur(x,(0,0),s)
def pack(x):return np.rint(np.clip(x,0,1)*255).astype('uint8')
def run(r):
    k=r['scene']
    folder=base/k
    out=folder/'post'
    v=folder/'video'
    out.mkdir(exist_ok=True)
    if (out/'ready.json').exists():return
    start=time.monotonic()
    meta=json.loads((v/'complete.json').read_text())
    c=np.load(folder/'poses.npz')
    K,T=c['center'],c['T']
    assert np.allclose(K[24],r['K']) and np.allclose(T[24],r['T'])
    assert digest(folder/'poses.npz')==meta['pose']
    assert digest(v/'raw.npy')==meta['sha']
    src=np.asarray(Image.open(prev/'init'/k/'wide.png'),dtype='f')/255
    z=np.load(prev/'init'/k/'wide_depth.npy')
    z[:,28:-28]=np.load(paths(r['n'],False)[1]/'depth_layers.npy')[0]
    first=src[:,28:-28]
    u=first
    clips=[pack(first)]
    data=[]
    for i in range(1,25):
        p=f'{i:02d}.png'
        raw=center(v/p)
        w=center(folder/'A'/p)
        _,seen,edge=project(src,z,K[0],K[i],T[i])
        core=seen&~edge
        assert core.sum()>500
        bias=np.median((raw-w)[core],0).clip(-.15,.15)
        color=np.clip(raw-bias,0,1)
        # Limit unsupported changes, restore the input on observed surfaces.
        temp=temporal(color[:,:,::-1],u[:,:,::-1])
        u=color
        mismatch=blur(np.abs(color-w).mean(2),5)
        reliability=blur(temp.astype('f'),2)/(1+(mismatch/.15)**2)
        weight=blur((~seen).astype('f'),2)
        fixed=w+weight[...,None]*(color-w)
        trust=weight*(.2+.8*reliability)
        gated=w+trust[...,None]*(color-w)
        clips.append(pack(gated))
        data.append(dict(frame=i,bias=bias.tolist(),area=float((~seen&~edge).mean()),weight=float(trust.mean())))
        if i==24:
            for name,x in dict(render=w,raw=raw,color=color,fixed=fixed,gated=gated).items():
                Image.fromarray(pack(x)).save(out/(name+'.png'))
            np.savez_compressed(out/'gate.npz',seen=seen,edge=edge,temp=temp,weight=trust,reliability=reliability)
    encoder="import sys,numpy as np,imageio.v2 as io; a=np.frombuffer(sys.stdin.buffer.read(),np.uint8).reshape(25,320,512,3); io.mimwrite(sys.argv[1],a,fps=8,quality=9,ffmpeg_params=['-threads','2'])"
    subprocess.run([root/'envs/video/bin/python','-c',encoder,out/'gated.mp4'],input=np.stack(clips).tobytes(),check=True)
    (out/'ready.json').write_text(json.dumps(dict(scene=k,code=digest(Path(__file__)),video=meta['sha'],seconds=time.monotonic()-start,log=data),indent=2))
    print('Post',r['n'],data[-1],flush=True)
if __name__=='__main__':run(next(r for r in rows if str(r['n'])==sys.argv[1]))
