"""Offline cross-cohort diagnostics, including a check for single-scene dependence."""
import os,sys,hashlib,json
from pathlib import Path
from statistics import fmean,median
from itertools import permutations
import numpy as np
from PIL import Image,ImageDraw
from choice_panel import font,INK,SUB,RED,TITLES
from choice_twelve import COHORTS,REGIONS,METRICS,read_csv,write_csv,build
root=Path(os.environ['R'])/'results'
base=root/'choice8'
methods=['flash','view','genrec']+(['gen3c'] if len(sys.argv)>1 and sys.argv[1]=='full' else [])
trial='_'.join(methods)
dst=base/('twelve_'+trial)
folders=[base/'tables'/trial,base/'extra/tables'/trial]
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for folder in folders:
    assert (folder/'compare.html').is_file()
if (dst/'extra/manifest.json').exists():
    for group,folder in zip(COHORTS,folders):
        for fn in ['scenes.csv','manifest.json','compare.html']:
            assert hashfile(folder/fn)==hashfile(dst/group/fn)
    build(dst,None,None)
else:
    build(dst,*folders)
read=lambda p:json.loads(p.read_text())
rows=read_csv(dst/'scenes.csv')
by={(a['name'],a['method'],a['region']):a for a in rows}
keys={**COHORTS['first'],**COHORTS['extra']}
assert len(keys)==12
def improvement(n,a,b,z,k):
    return METRICS[k]*(float(by[n,a,z][k])-float(by[n,b,z][k]))
sensitivity=[];case_wins=[]
for z in REGIONS:
    for a,b in permutations(methods,2):
        for metric in METRICS:
            values={n:improvement(n,a,b,z,metric) for n in keys}
            loo={n:fmean(v for j,v in values.items() if j!=n) for n in keys}
            sensitivity.append(dict(region=z,method=a,reference=b,metric=metric,
                gain=fmean(values.values()),median_gain=median(values.values()),max_gain=max(values.values()),
                min_gain=min(values.values()),min_leave_one_out=min(loo.values()),omitted_for_min=min(loo,key=loo.get),
                max_leave_one_out=max(loo.values()),omitted_for_max=max(loo,key=loo.get)))
    for a in methods[1:]:
        others=[m for m in methods if m!=a]
        for refset,refs in [('all',others),('flash_and_view',['flash','view'])]:
            if a=='view' and refset=='flash_and_view':continue
            for n in keys:
                vals={k:int(all(improvement(n,a,b,z,k)>0 for b in refs)) for k in METRICS}
                case_wins.append(dict(region=z,name=n,method=a,vs=refset,**vals,all_three=int(all(vals.values()))))
write_csv(dst/'sensitivity.csv',sensitivity)
write_csv(dst/'wins.csv',case_wins)
cost=[];provenance=[];clips={}
for (cohort,names),folder in zip(COHORTS.items(),folders):
    extra=cohort=='extra'
    pool=base/'extra' if extra else root
    meta=read(folder/'manifest.json')
    assert meta['methods']==methods
    for record in meta['scenes']:
        n,key=record['name'],record['scene']
        assert n in names and key==by[n,'flash','all']['scene']
        pose=pool/'hq25'/key
        cam=read(pose/'condition.json')
        clip=read(pose/'video/complete.json')
        p=base/n
        gen=read(p/'genrec/complete.json')
        dep=read(p/'genrec/depth.json')
        assert cam['seed']==clip['seed']==gen['seed']==123
        assert cam['pose_sha']==clip['pose']==gen['input_pose_sha']==hashfile(pose/'poses.npz')
        assert cam['source_sha']==hashfile(pose/'source.png')
        assert gen['output']==record['sha256']['genrec'] and gen['depth']==dep['depth_sha']
        assert gen['source_only'] and cam['input_hash']==clip['inputs']
        paths={'flash':pose/'post/render.png','view':pose/'post/raw.png','genrec':p/'genrec/final.png',
               'gt':(base/'extra/refs'/n if extra else root/'detail20'/key)/'GT.png'}
        if not extra:
            from trust7_common import trials
            from trust7_score import readref
            t=next(t for t in trials() if t['name']==n)
            original=np.rint(readref(t)*255).astype('uint8')
        else:original=np.asarray(Image.open(paths['gt']).convert('RGB'))
        if extra:assert hashfile(paths['gt'])==record['gt_sha']
        def log(m,stage,sec,peak,res):
            cost.append(dict(group=cohort,name=n,method=m,stage=stage,seconds=round(sec,3),
                             peak_allocated_MiB=round(peak,1),peak_reserved_MiB=round(res,1)))
        log('flash','25_renders',cam['seconds'],cam['peak_alloc_MiB'],cam['peak_reserved_MiB'])
        log('view','load_and_generate',clip['seconds'],clip['peak_MiB'],clip['reserved_MiB'])
        for stage,rec in [('source_depth',dep),('generate',gen)]:
            log('genrec',stage,rec['seconds'],rec['peak_allocated_MiB'],rec['peak_reserved_MiB'])
        if 'gen3c' in methods:
            m=read(p/'gen3c/config.json')
            assert m['status']=='complete' and m['pose_sha']==cam['pose_sha'] and m['seed']==123
            assert m['source_sha']==cam['source_sha'] and m['final_sha']==record['sha256']['gen3c']
            assert m['num_frames']==121 and m['steps']==35
            with np.load(p/'gen3c/cameras.npz') as a,np.load(pose/'poses.npz') as c:
                assert np.allclose(a['T_scene'][::5],c['T'],atol=1.e-6)
            paths['gen3c']=p/'gen3c/final.png'
            for item in m['stages']:
                log('gen3c',item['phase'],item['seconds'],item['peak_allocated_MiB'],item['peak_reserved_MiB'])
        x1,y1,x2,y2=record['box_xyxy']
        assert (x2-x1,y2-y1)==(200,124)
        for method in methods+['gt']:
            if method!='gt':
                assert hashfile(paths[method])==record['sha256'][method]
                im=Image.open(paths[method]).convert('RGB')
            else:im=Image.fromarray(original)
            assert im.size==(512,320)
            clips[n,method]=im.crop((x1,y1,x2,y2))
        provenance.append(dict(group=cohort,name=n,scene=key,angle=by[n,'flash','all']['angle'],
                         x=x1,y=y1,w=x2-x1,h=y2-y1,seed=cam['seed'],pose_sha=cam['pose_sha'],
                         source_sha=cam['source_sha'],gate_sha=record['policy'],**record['sha256']))
write_csv(dst/'runtime.csv',cost)
write_csv(dst/'inputs.csv',provenance)
def sheet(suffix,ids):
    cols=methods+['gt']
    W=166+236*len(cols)
    canvas=Image.new('RGB',(W,125+158*len(ids)),'white')
    draw=ImageDraw.Draw(canvas)
    def text(x,y,s,size,color=INK):
        draw.text((x,y),s,fill=color,font=font(size),anchor='lm')
    text(16,31,'约 20° 新视角    /    同机位固定红框局部',24)
    text(W-545,32,'左侧编号对应整图。每列同一裁剪，无额外锐化。',18,SUB)
    for j,m in enumerate(cols):
        text(157+236*j,78,TITLES[m],19)
    for i,n in enumerate(ids):
        y=100+i*158
        text(16,y+51,n,21,SUB)
        text(16,y+84,keys[n],19)
        for j,m in enumerate(cols):
            x=157+236*j
            canvas.paste(clips[n,m].resize((224,139),Image.Resampling.BICUBIC),(x,y))
            if m=='flash':draw.rectangle((x-2,y-2,x+225,y+140),outline=RED,width=2)
    canvas.save(dst/('zooms_'+suffix+'.jpg'),quality=96,subsampling=0)
sheet('stairs',['030','032','211','225','102','123'])
sheet('interiors',['038','069','129','013','078','224'])
print('Verified',len(keys),'scenes, methods',methods)
for a in methods[1:]:
    print(a,'all three wins',[(z,[r['name'] for r in case_wins if r['region']==z and r['vs']=='all'
          and r['method']==a and r['all_three']]) for z in ['new','visible']])
