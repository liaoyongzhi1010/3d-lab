from board75 import ROOT,Image,ImageDraw,NAVY,MUTED,TEAL,RED,RULE,text
import csv,numpy as np
def load(f):
    with (ROOT/f).open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
ids=['H05','H01','H14','H15']
rows=load('per_layer75.csv');summary=load('paired75.csv')
def get(step,status,key):
    return np.mean([np.mean([float(r[key]) for r in rows if r['id']==i and int(r['step'])==step and r['status']==status]) for i in ids])
steps=list(range(3,36,4))
measures=['eye_pct','control_pct']
data=[dict(step=j,status=state,**{k:get(j,state,k) for k in measures}) for j in steps for state in ['bad','good']]
with (ROOT/'trajectory.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
im=Image.new('RGB',(1850,960),'white');d=ImageDraw.Draw(im)
text(d,54,65,'后脑区域对参考图的注意力随去噪步数变化',45,NAVY,True,'lm')
text(d,54,136,'相同物体、相同深度与机位　·　4 件玩偶，每件 3 个种子和 2 个观察位置　·　5 个中分辨率层',28,MUTED,False,'lm')
for x,t,c in [(1320,'有异常眼斑',RED),(1590,'无异常眼斑',TEAL)]:
    d.line((x,68,x+52,68),c,5);text(d,x+64,65,t,26,c,True,'lm')
d.line((54,196,1796,196),RULE,2)
for j,k in enumerate(measures):
    x0=110+j*905;y0=724;h=390;width=730
    text(d,x0,255,['参考图眼部','相邻等面积对照区'][j],34,NAVY,True,'lm')
    for level in (0,2,4,6,8):
        y=y0-h*level/8
        d.line((x0,y,x0+width,y),RULE,2)
        text(d,x0-18,y,str(level)+'%',23,MUTED,False,'rm')
    for l,s in enumerate(steps):text(d,x0+width*l/8,y0+38,str(s),23,MUTED)
    for st,c in [('good',TEAL),('bad',RED)]:
        ys=[r[k] for r in data if r['status']==st]
        assert max(ys)<8
        pts=[(x0+width*l/8,y0-h*v/8) for l,v in enumerate(ys)]
        d.line(pts,c,6)
        for x,y in pts:d.ellipse((x-7,y-7,x+7,y+7),fill=c)
    r=next(r for r in summary if r['scope']=='eyes' and r['id']=='equal_object_mean' and r['metric']==k)
    text(d,x0+width/2,831,'中期均值　有异常 %.2f%%　 无异常 %.2f%%'%(float(r['bad_pct']),float(r['good_pct'])),28,NAVY,True)
text(d,54,912,'横轴为去噪步（从 0 计），纵轴为占全部注意力的百分比。中期取 11、15、19、23 步。各物体等权，曲线反映关联。',25,MUTED,False,'lm')
im.save(ROOT/'trajectory.png')
