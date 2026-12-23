"""Rebuild CSV files and the offline review page from the raw results and annotations."""
from verify import *
from statistics import mean, median
import html
def emit(name,rows):
    with (R/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
ann={r['ID']:r for r in load(R/'code/annotations.json')}
def counts(e):return '、'.join(f'V{k} × {v}' for k,v in e['counts'].items()) or '不计数'
cases=[];pairs=[];rev=[];additional=[];scores=[]
names={'stool':'圆凳','rack':'球头架','bench':'长椅','fork':'木柄叉','lamp':'灯架','comb':'梳状柱列'}
for k in list(ann)+[d.name for d in sorted((R/'cases').iterdir()) if d.is_dir() and d.name not in ann]:
    d=R/'cases'/k;m=load(d/'record.json');s=load(R/'scores'/(k+'.json'));e=ann.get(k)
    if k.startswith('N'):
        shape,n,angle=load(d/'input.json')['shape']
        src=f'{names[shape]} / 设计数 {n} / 输入方位 {angle}°'
        scores.append(s['met3r'])
    else:src=m['split']+'/'+m['object']
    row={'ID':k,'来源或输入设计':src,'用途':e['tag'] if e else '保留原始输出','种子':m['seed'],'步数':m['steps'],'MEt3R↓':round(s['met3r'],7),'平均重叠比例':round(s['overlap'],7),'六图SHA256':m['sha']}
    cases.append(row)
    for p in s['pairs']:
        pairs.append({'ID':k,'种子':m['seed'],'视图A':p['v'],'视图B':p['next'],'MEt3R↓':p['met3r'],'重叠比例':p['overlap']})
    if e:
        replay=load(R/'复跑'/k/'record.json')
        rev.append({'ID':k,'物体':e['name'],'用途':e['tag'],'种子':m['seed'],'视图内可见计数':counts(e),'核对依据':e['note'],'MEt3R↓':round(s['met3r'],6),'逐像素相同':replay['identical'],'复跑像素MAE_0到255':round(replay['mae'],8),'最大通道绝对差':replay['max_abs']})
    else:additional.append(row)
emit('cases.csv',cases); emit('pairs.csv',pairs);emit('review.csv',rev)
assert len(scores)==48
out=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>3.1 · 六视图核对</title>
<style>
body{max-width:1240px;margin:auto;padding:26px;background:#f3f6f9;color:#182f48;font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}main,article{margin:20px 0;padding:22px;background:white;border-radius:13px}h1,h2{line-height:1.3;margin:12px 0}a{color:#006780;text-decoration:underline;text-underline-offset:3px}img{display:block;max-width:100%;margin:12px auto}nav a,article a{margin-right:10px}summary{cursor:pointer;color:#06677c;font-weight:bold;margin:14px 0}small{color:#51667b}b{color:#ac3e28}table{border-collapse:collapse;margin:14px 0;width:100%;text-align:left}th,td{padding:8px;border-bottom:1px solid #dfebef}tr:hover{background:#edfafb}nav{display:flex;flex-wrap:wrap;gap:8px}h2 small{font-size:15px}article>a:has(img){margin:0}@media(max-width:640px){body{padding:8px}main,article{padding:12px}table{font-size:12px}h1{font-size:24px}}</style>
<main><small>第三章　/　3.1　/　基线核对 · 待检查</small><h1>同一排部件，换个角度还能数对吗？</h1>
<p>先看横梁或齿座的两端，再数中间的部件。每行都来自 Zero123++ v1.1 同一次无深度引导生成。点击图可放大，展开卡片可看原始拼图、编号和复跑输出。</p>
<nav><a href="#focus">逐组检查</a><a href="#X214">玩具马待核</a><a href="#X012">圆凳排除理由</a><a href="#pool">新增 48 组</a><a href="review.csv">人工记录</a><a href="cases.csv">每组数据</a><a href="pairs.csv">324 对指标</a><a href="README.md">复现说明</a></nav>
<a href="图表/00-局部对照.png"><img src="图表/00-局部对照.png" alt="椅背和叉齿的计数"></a></main><main id="focus"><h2>核对清单</h2><p>前三组优先检查，后两组补充。玩具马和两个圆凳不计入五组计数冲突。抽取这些案例只为说明问题，不估计模型失败率。</p><table><tr><th>样本</th><th>对照</th><th>计数</th><th>MEt3R ↓</th></tr>''']
for e in rev:
    k=e['ID'];out.append(f"""<tr><td><a href="#{k}">{k} {e['物体']}</a></td><td>{e['用途']}</td><td>{e['视图内可见计数']}</td><td>{e['MEt3R↓']:.4f}</td></tr>""")
out.append('</table></main>')
for r in rev:
    k=r['ID'];e=ann[k];d=f'cases/{k}';s=load(R/'scores'/(k+'.json'))
    out.append(f"""<article id="{k}"><small>{e['tag']}　/　随机种子 {r['种子']}　/　36 步　/　MEt3R {s['met3r']:.4f}</small><h2>{k}　{e['name']}　<small>{counts(e)}</small></h2><p>{e['note']}</p><a href="图表/{k}.png"><img loading="lazy" src="图表/{k}.png" alt="{e['name']}的原图与六视图"></a>""")
    if e['marks']:out.append(f'<details><summary>放大并逐个计数</summary><a href="图表/{k}-zoom.png"><img loading="lazy" src="图表/{k}-zoom.png" alt="计数编号"></a></details>')
    out.append(f'<p><a href="{d}/input.png">输入原图</a><a href="{d}/reference.png">模型输入</a><a href="{d}/views.png">无框六图</a><a href="复跑/{k}/views.png">复跑六图</a><a href="复跑/{k}/record.json">复跑记录</a><a href="scores/{k}.json">逐对指标</a></p>')
    out.append('<details><summary>原始切片和相邻视图对的 MEt3R</summary><table><tr><th>视图</th><th>下一幅</th><th>MEt3R ↓</th><th>估计重叠比例</th></tr>')
    for p in s['pairs']:
        v=p['v'];out.append(f"""<tr><td><a href="{d}/V{v}.png">V{v}</a></td><td>V{p['next']}</td><td>{p['met3r']:.4f}</td><td>{p['overlap']:.1%}</td></tr>""")
    out.append('</table></details></article>')
out.append(f'<main id="pool"><h2>新增样本全集</h2><p>48 次生成，包含同类几何的不同输入角度及种子。按次等权，MEt3R 均值 {mean(scores):.4f}，中位数 {median(scores):.4f}。六个相邻视图对的均值不能代替局部计数。存档样本另列。</p>')
for i in range(1,49,6):
    v=f'图表/全览-N{i:02d}.png'
    out.append(f'<details><summary>N{i:02d} 至 N{i+5:02d}</summary><a href="{v}"><img loading="lazy" src="{v}" alt="未筛选六视图"></a></details>')
out.append('</main></html>')
(R/'index.html').write_text(''.join(out),'utf8')
