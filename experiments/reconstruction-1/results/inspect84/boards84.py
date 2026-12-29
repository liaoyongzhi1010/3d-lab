"""Native vector-only charts. Use Feishu docs +update, whiteboard type svg."""
from pathlib import Path
import csv,html
def rows(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
blue='#23589B';teal='#00796D';black='#102E45';gray='#4F6578';bg='#E4EBF2'
def box(x,y,w,h,c,r=0):v.append(f'<rect x="{x}" y="{y}" width="{w:.1f}" height="{h}" rx="{r}" fill="{c}"/>')
def txt(x,y,t,size=24,c=black,b=False):v.append(f'<text x="{x}" y="{y}" font-family="PingFang SC, sans-serif" font-size="{size}" font-weight="{700 if b else 400}" fill="{c}">{html.escape(t)}</text>')
def save(name):Path('figs/'+name+'.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="542" viewBox="0 0 1240 542">'+''.join(v)+'</svg>')
v=[];box(0,0,1240,542,'#FFFFFF')
txt(42,54,'加入共享几何后，有多少组结果改善？',37,black,True)
txt(42,103,'26 件物体，每件 3 个种子。条长表示改善比例，右侧标出改善数与总数。',23,gray)
txt(282,166,'按物体与种子配对',25,blue,True);txt(777,166,'同一物体三个种子均改善',25,teal,True)
for j,(t,r) in enumerate(zip(['六视图 MEt3R','六视图 LPIPS','六视图 IoU','重建 LPIPS','重建 IoU'],[r for r in rows('stability/summary.csv') if r['scope']=='all'])):
    y=202+66*j
    txt(42,y+22,t,26,black,True)
    for x,n,N,c in [(282,int(r['n_pairs_better']),78,blue),(777,int(r['n_objects_3of3']),26,teal)]:
        box(x,y,310,24,bg,6);box(x,y,310*n/N,24,c,6);txt(x+335,y+22,f'{n}/{N}',25,c,True)
save('wins')
v=[];box(0,0,1240,542,'#FFFFFF')
txt(42,54,'同一张输入，谁提供的六视角深度更接近真值？',36,black,True)
txt(42,103,'26 件物体 × 6 个机位，先对每件物体取均值。同一列内使用相同标尺。',23,gray)
txt(314,166,'前景 IoU ↑',27,black,True);txt(785,166,'共同区域深度 MAE ↓',27,black,True)
stats=rows('front-depth-stats.csv')
def val(k,a):
    return float(next(r for r in stats if r['scope']=='all' and r['metric']==k and r['other']==('SI' if a=='F' else a))['tgs_mean' if a=='F' else 'other_mean'])
for j,(a,t) in enumerate([('SI','Splatter Image'),('TR','TRELLIS'),('F','TGS')]):
    y=210+88*j;c=[gray,blue,teal][j];txt(42,y+26,t,29,c,True)
    for x,k,m in [(314,'depth_iou',1.),(785,'mae_shared',.10)]:
        q=val(k,a);box(x,y,279,30,bg,6);box(x,y,279*q/m,30,c,6);txt(x+300,y+26,f'{q:.4f}',25,c,True)
txt(42,495,'共同区域为真值与三种方法都覆盖的前景，平均占真值前景的 48.7%。',23,gray)
save('depthscores')
