"""Paired no-depth evidence for a conservative postprocess. No ground truth / labels."""
from pathlib import Path
import os,numpy as np,json,time,hashlib
from PIL import Image
root=Path(__file__).resolve().parent
archive=Path(os.environ.get('CH3_ARCHIVE', root.parent if (root.parent/'inspect65/runs/H05-123/F.png').exists() else root.parent/'inspect69/archive'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def tile(p):return np.array(Image.open(p).convert('RGB')).reshape(3,320,2,320,3).transpose(0,2,1,3,4).reshape(6,320,320,3)
def stack(a):return np.concatenate([np.concatenate(a[i:i+2],1) for i in (0,2,4)],0)
def vote(row):
    k=row['id']+'-'+str(row['seed'])
    a,f=[archive/row[q][0] for q in 'AF'];s=root/'runs'/(k+'-S')
    sm=read(s/'meta.json')
    assert sha(a)==row['A'][1] and sha(f)==row['F'][1]==sm['source_rgb'] and sha(s/'rgb.png')==sm['rgb']
    start=time.monotonic()
    F=tile(f);A=tile(a);S=tile(s/'rgb.png')
    active=tile(s/'change.png')[...,0]>0
    base=root.parent/'inspect77/fields'/k
    mp=base/'A-masks.png'
    am=read(base/'A-input.json')
    assert sha(mp)==am['mask'] and am['source']==row['A'][1]
    mask=np.stack(np.split(np.array(Image.open(mp).convert('L')),6,1))>127
    votes=[]
    for j in sm['regions']:
        p=sm['details'][j];v=p['view'];x,y,w,h=p['xywh']
        # Inspect a box twice the candidate size in the matched no-depth image.
        r=max(4,round(max(w,h)*.5))
        W=(v,slice(max(0,y-r),y+h+r),slice(max(0,x-r),x+w+r))
        im=A[W].astype(float);fg=mask[W]
        core=np.asarray(p['core']);ctx=np.asarray(p['context'])
        same=(np.linalg.norm(im-ctx,axis=-1)<55)&fg
        evidence=(np.linalg.norm(im-core,axis=-1)<60)&fg
        supported=bool(same.sum()>=p['pixels'] and evidence.sum()<max(4,.12*p['pixels']))
        votes.append(dict(region=j,view=int(v)+1,matching=float(same.mean()),similar=int(evidence.sum()),local_test=bool(same.mean()>=.60 and evidence.sum()<max(4,.12*p['pixels'])),surface_px=int(same.sum()),support=supported))
    # Be conservative: accept only coherent sets, never selectively erase one mark in a cluster.
    allow=len({v['view'] for v in votes})>=2 and all(v['support'] for v in votes)
    valid=active if allow else np.zeros_like(active)
    C=np.where(valid[...,None],S,F)
    d=root/'runs'/(k+'-C');d.mkdir(parents=True,exist_ok=True)
    (d/'rgb.png').write_bytes((s/'rgb.png' if allow else f).read_bytes())
    assert np.array_equal(C,tile(d/'rgb.png'))
    Image.fromarray(stack(valid.astype('uint8'))*255).save(d/'change.png')
    meta={b:sm[b] for b in ('id','seed','reference','source_rgb','depth','geometry','steps','strength')}
    meta.update(arm='C',rgb=sha(d/'rgb.png'),modified=sha(d/'change.png'),votes=votes,pixels=int(valid.sum()),a_rgb=sha(a),a_mask=am['mask'],s_rgb=sm['rgb'],script=sha(Path(__file__)),seconds=time.monotonic()-start)
    (d/'meta.json').write_text(json.dumps(meta,indent=1))
    if active.any():print(k,int(active.sum()),int(valid.sum()),[(v['view'],round(v['matching'],2),v['similar']) for v in votes if v['support']])
    return k,meta
if __name__=='__main__':
    source={};jobs=[]
    for row in read(root.parent/'inspect77/plan.json'):
        k,m=vote(row)
        name=k+'-C'
        if m['pixels']==0:source[name]=k+'-F'
        elif m['rgb']==m['s_rgb']:source[name]=k+'-S'
        else:source[name]=name;jobs.append(name)
    (root/'csource83.json').write_text(json.dumps(source,indent=1))
    (root/'cqueue83.txt').write_text(' '.join(jobs))
    print('New score/reconstruction jobs',jobs)
