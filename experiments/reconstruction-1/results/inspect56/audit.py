"""CPU audit after detection. Use GT only here for diagnostics and camera checks."""
from pathlib import Path
import numpy as np,os,json,csv
from PIL import Image
from scipy.ndimage import distance_transform_edt
from pipeline import cameras
def read(f):return json.loads(Path(f).read_text())
E,K=cameras()
L=cameras(size=640)[1][0].astype('d')
S=np.array([[0,1,0,0],[0,0,-1,0],[-1,0,0,2],[0,0,0,1.]])
def project(j,d,m):
    y,x=np.nonzero(m)
    xy1=np.stack([x+.5,y+.5,np.ones_like(x)],1)
    v=E[j].astype('d')
    p=(xy1@np.linalg.inv(K[j].astype('d')).T*d[m,None]-v[:3,3])@np.linalg.inv(v[:3,:3]).T
    uvz=(p@S[:3,:3].T+S[:3,3])@L.T
    uv=uvz[:,:2]/uvz[:,2:]
    assert uvz[:,2].min()>.05
    xx,yy=np.floor(uv).astype(int).T
    return (yy.clip(0,639),xx.clip(0,639)),((xx<0)|(yy<0)|(xx>=640)|(yy>=640)),np.abs(uv-np.round(uv)).min(1)
def run():
    rows=[]
    for group in ['dev','test']:
        for i in read(group+'.json'):
            src=Path('../inspect55/data')/i;out=Path('data')/i
            m=np.asarray(Image.open(src/'input.png').getchannel('A'))>127
            hor=m.cumsum(1);ver=m.cumsum(0)
            inside=((hor>0)&(hor<hor[:,[-1]]))|((ver>0)&(ver<ver[[-1],:]))
            dist=distance_transform_edt(~m)
            gap=inside&(dist>2)
            with np.load(out/'detection.npz') as z:assert np.array_equal(z['gap'],gap)
            with np.load(out/'surface.npz') as z:pred=z['projected'].astype(bool)
            with np.load(src/'signals.npz') as z:d=z['tgs']
            with np.load(src/'truth.npz') as z:
                t=z['gt'];assert np.allclose(z['view'],E) and np.allclose(z['K'],K)
            if i[0]=='G':
                with np.load(Path(os.environ['LAB'])/read(src/'truth.json')['source']) as z:
                    assert np.allclose(z['source'],S) and np.allclose(z['source_K'],L)
            with np.load(src/'masks.npz') as z:b=z['bridge'].astype(bool)
            isclear=int(read(src/'boxes.json')['clear'])
            trace={}
            for j in range(6):
                fg=d[j]>0
                at,oob,margin=project(j,d[j],fg)
                diff=pred[j][fg]!=(gap[at]&~oob)
                assert not (diff & (margin>0.001)).any()
                truth,gtout,_=project(j,t[j],t[j]>0)
                core=b[j][fg]
                good=core&~oob
                trace['v'+str(j+1)]=np.stack([at[1][good],at[0][good],m[at][good],gap[at][good]],1).astype('<u2')
                alpha=(m[at]&good).sum()
                rim=((dist[at]>0)&(dist[at]<=2)&good).sum()
                ext=((dist[at]>2)&~inside[at]&good).sum()
                hit=(gap[at]&good).sum()
                assert alpha+rim+ext+hit==good.sum()
                rows.append(dict(id=i,split=group,view=j+1,clear=isclear,core=core.sum(),onto_object=alpha,near_edge=rim,
                        outside_gap=ext,onto_gap=hit,outside_frame=(oob&core).sum(),gt_pixels=len(gtout),
                        gt_to_gap=(gap[truth]&~gtout).sum(),compared=len(diff),float_differences=diff.sum()))
            np.savez_compressed(out/'trace.npz',mask=m.astype('u1'),**trace)
    with open('projection_audit.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print('audit',len(rows),'views',sum(r['float_differences'] for r in rows),sum(r['compared'] for r in rows))
    for group in ['clear','N25','H17','H20','G11','G05','N07']:
        a=[r for r in rows if (r['split']=='test' and r['clear'])] if group=='clear' else [r for r in rows if r['id']==group]
        print(group,*[sum(r[k] for r in a) for k in ['core','onto_object','near_edge','outside_gap','onto_gap','outside_frame','gt_pixels','gt_to_gap']])
if __name__=='__main__':run()
