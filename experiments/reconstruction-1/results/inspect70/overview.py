"""Validated plots from the four depth inputs and previously generated A/F six-views."""
from show import *
import html,hashlib
from statistics import mean
def readcsv(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
ref=home.parent/'inspect69'
g={(r['id'],r['arm']):r for r in readcsv(home/'data-objects.csv')}
z={r['id']:r for r in readcsv(home/'depth-objects.csv')}
old=readcsv(ref/'data/matched.csv')
assert len(old)==78 and len(g)==104 and len(z)==26
for t in plan:
    i=t['id']; m=stat(i)
    assert sha(home/'predict.py')==m['script'] and m['input']==sha(v.raw(i,t['seed'],'input'))
    assert m['base']==m['F']==sha(v.raw(i,t['seed'],'tgs'))
    assert m['replay_pixels']==m['replay_max']==0
    assert m['device']=='NVIDIA RTX A6000'
    for a in 'FKCB':assert m[a]==sha(home/'data'/i/(a+'.png'))
    for n in t['seeds']:
        r=next(q for q in old if q['id']==i and int(q['seed'])==n)
        for a in 'AF':assert sha(v.raw(i,n,a))==r['sha_'+a] and r['status_'+a]=='verified'
def sheet():
    metrics=['met3r','lpips','iou']
    rows=[]
    for t in plan:
        i=t['id'];rx=[q for q in old if q['id']==i]
        d=dict(id=i,label=t['label'],seeds=' / '.join(r['seed'] for r in rx))
        d.update({'prior_iou_'+a:float(g[(i,a)]['iou']) for a in 'FKCB'})
        d.update({k:float(z[i][k]) for k in ('coverage','z_mae_F','z_mae_C','abs_rel_F','abs_rel_C')})
        for k in metrics:
            for a in 'AF':
                d['output_'+k+'_'+a]=mean(float(r[k+'_'+a]) for r in rx)
        d['joint_wins_F_vs_A']=sum(all(float(r[k+'_F'])<float(r[k+'_A']) for k in ['met3r','lpips']) for r in rx)
        rows.append(d)
    with (home/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    return rows
def compare(cases,name):
    s=198;x0=33;gap=24;y0=119
    groups=[('F','TGS 灰度输入',v.navy),('C','TGS 彩色输入',v.teal),('GT','同机位真实渲染',v.gray)]
    width=x0*2+s+3*(s*2+gap+4);rows=s+51
    img=Image.new('RGB',(width,y0+rows*len(cases)+55),'white')
    d=ImageDraw.Draw(img)
    v.label(d,(x0,36),'只改变 TGS 输入的颜色    /    六个目标视角的平均轮廓 IoU',29,v.navy,True)
    v.label(d,(x0+s//2,87),'单图输入',21,v.navy,True,'mm')
    for j,(_,lab,c) in enumerate(groups):v.label(d,(x0+s+gap+j*(2*s+gap+4)+s,87),lab,22,c,True,'mm')
    for j,(i,p,q) in enumerate(cases):
        t=next(t for t in plan if t['id']==i);y=y0+j*rows
        img.paste(v.frames(i,t['seed'],'input').resize((s,s),Image.Resampling.LANCZOS),(x0,y))
        v.label(d,(x0+s//2,y+s+22),i+'　'+t['label'],19,v.navy,True,'mm')
        for k,(arm,lab,c) in enumerate(groups):
            tiles=views(i,arm,'data') if arm!='GT' else v.frames(i,t['seed'],'GT')
            x=x0+s+gap+k*(2*s+gap+4)
            for u,view in enumerate([p,q]):
                key={'H02':{1:(106,43,118,84),4:(99,39,113,94)},'X211':{1:(119,48,157,123),5:(94,35,143,120)}}.get(i,v.boxes.get(i,{}))
                mark=key.get(view,key.get(str(view)))
                v.paste(d,img,tiles,view-1,x+u*(s+4),y,s,mark)
            desc=('V%d　/　V%d'%(p,q))+('    IoU %.3f'%float(g[(i,arm)]['iou']) if arm!='GT' else '　仅用于评价')
            v.label(d,(x+s,y+s+22),desc,18,c,False,'mm')
    v.label(d,(x0,img.height-29),'固定前景阈值 0.50。深蓝为背景。红框提示核对部位，图中显示两个机位，分数覆盖全部六个机位。',19,v.gray)
    v.save(img,home/name)
def actual(i):
    t=next(t for t in plan if t['id']==i)
    s=212;step=s+5;x0=203;y0=121
    im=Image.new('RGB',(x0+step*6+15,y0+step*7+63),'#fafcfe')
    d=ImageDraw.Draw(im)
    v.label(d,(20,39),i+'　'+t['label']+'    /    同一张照片，三个随机种子',27,v.navy,True)
    v.label(d,(im.width-20,39),'A   无引导      F   TGS 固定引导 0.75',22,v.gray,False,'rm')
    v.label(d,(95,87),'输入原图',20,v.navy,True,'mm')
    im.paste(v.frames(i,t['seed'],'input').resize((144,144),Image.Resampling.LANCZOS),(24,y0))
    for k in range(6):v.label(d,(x0+k*step+s//2,87),'V'+str(k+1),21,v.navy,True,'mm')
    for j,(arm,n) in enumerate([('tgs',t['seed'])]+[(a,n) for n in t['seeds'] for a in 'AF']):
        y=y0+step*j;tiles=v.frames(i,n,arm)
        if j==0:v.label(d,(15,y+174),'TGS 预测深度',21,v.teal,True)
        else:
            score=next(q for q in old if q['id']==i and int(q['seed'])==n)
            v.label(d,(16,y+73),arm+'    seed '+str(n),21,v.teal if arm=='F' else v.navy,True)
            for l,k in enumerate(['met3r','lpips']):v.label(d,(16,y+107+l*27),['MEt3R','LPIPS'][l]+'   %.3f'%float(score[k+'_'+arm]),17,v.gray)
        for k in range(6):
            box=v.boxes.get(i,{}).get(str(k+1))
            if i=='H05' and k==4:box=(62,45,190,169)
            v.paste(d,im,tiles,k,x0+step*k,y,s,box)
    v.label(d,(18,im.height-33),'既有 A/F 生成图。每对种子和输入相同。前景阈值 0.5。红框为核对区，MEt3R 与 LPIPS 越低越好。',18,v.gray)
    v.save(im,home/'af'/(i+'.jpg'))
if __name__=='__main__':
    rows=sheet()
    compare([('H02',1,4),('X211',1,5),('X082',2,5)],'color.jpg')
    for r in rows:actual(r['id'])
    print('OK',len(rows),sum(r['joint_wins_F_vs_A'] for r in rows))
