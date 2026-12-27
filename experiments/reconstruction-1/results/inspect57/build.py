"""Render chapter.md once for offline HTML and for Lark XML. No external JavaScript."""
import re,csv,json,sys,html
from pathlib import Path
from xml.etree import ElementTree as ET
def read(p):return Path(p).read_text()
def rows(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def save(p,s):Path(p).write_text(s.strip()+'\n')
def fmt(s):
    s=html.escape(s)
    s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
    return re.sub(r'\[(.*?)\]\(([^)]+)\)',r'<a href="\2">\1</a>',s)
body=[];nav=[];lark=[];toc=[]
rev=sys.argv[1] if len(sys.argv)>1 else 'codex/chapter3'
url='https://github.com/liaoyongzhi1010/3d-lab/blob/'+rev+'/experiments/reconstruction-1/results/inspect57/'
def art(p,s):return '<a href="'+url+p+'">'+s+'</a>'
for block in read('chapter.md').strip().split('\n\n'):
    if block.startswith('# '):
        title=block[2:];continue
    if block.startswith('##'):
        tag='h3' if block.startswith('###') else 'h2'
        s=fmt(block.lstrip('# '))
        if tag=='h2':
            ident='s'+str(len(nav)+1)
            nav.append('<a href="#'+ident+'">'+s.split('　')[0]+'</a>')
            toc.append(s)
            body.append('<h2 id="'+ident+'">'+s+'</h2>');lark.append('<h2>'+s+'</h2>');continue
        data='<h3>'+s+'</h3>'
    elif block.startswith('!['):
        cap,p=re.fullmatch(r'!\[(.*)\]\((.+)\)',block).groups()
        cap=fmt(cap)
        body.append('<figure><a href="'+p+'"><img src="'+p+'" alt="'+cap+'"></a><figcaption>'+cap+'</figcaption></figure>')
        lark.append('<p>'+art(p,cap)+'</p>');continue
    elif block.startswith('|'):
        t=[[fmt(x.strip()) for x in line.strip('|').split('|')] for line in block.splitlines()]
        assert all(len(row)==len(t[0]) for row in t),block
        data='<table><thead><tr>'+''.join('<th>'+c+'</th>' for c in t[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+c+'</td>' for c in row)+'</tr>' for row in t[2:])+'</tbody></table>'
    else:
        data='<p>'+fmt(block)+'</p>'
    body.append(data);lark.append(data)
assert len(nav)==6 and not any('@' in x for x in body)
assets=[('chapter.md','第三章正文'),('figures/pipeline.png','流程图'),('generation/complete.csv','全部均值'),('generation/comparisons.csv','配对差值'),('generation/dual.csv','逐例双基线核对'),('generation/transfer.csv','深度与生成对照'),('generation/leave_one_out.csv','逐件剔除核查'),('figures/wins.png','五件双基线对照'),('figures/fine.png','关键失败案例'),('summary.csv','原评分统计'),('rank_summary.csv','排名统计'),('REPRODUCE.md','复现说明')]
lark.insert(0,'<p><b>第三章整理稿　｜　生成对照 26 件　·　深度主组 30 件</b></p>')
lark.insert(1,'<p>'+art('figures/pipeline.png','先看流程图')+'　·　'+art('figures/compare.png','红框对照')+'　·　'+art('README.md','全部图册与数据')+'</p>')
lark.extend(['<p>'+'　·　'.join(art(p,s) for p,s in assets[j:j+3])+'</p>' for j in range(0,len(assets),3)])
lark+=['<hr/>','<h1>分轮实验记录　共享三维先验与对照实验</h1>','<p>以下保留历次实验的参数和观察。各轮方法代号可能不同，汇总比较采用上方整理稿的定义。</p>']
xml='\n'.join(lark)
ET.fromstring('<doc>'+xml+'</doc>')
if len(sys.argv)>1:save('../sync57.xml',xml)
print('HTML and Feishu blocks',len(body),len(lark),len(xml.encode()),xml.count('<table>'))
names=json.loads(read('test.json'))
extra={'X082':'六柱椅背','X080':'四柱椅背','N10':'五灯支架','H13':'举臂玩偶','N24':'五齿工具'}
people=json.loads(read('generation/samples.json'))
groups=[('六视图生成 · 26 件',{'gen-'+i:people['names'][i] for i in (people['dev']+' '+people['scans']+' '+people['synth']).split()}),('几何评估 · 30 件',{i:r['name'] for i,r in names.items()}),('开发样本 · 5 件',extra)]
options=[];md=['# '+title,'[完整章节与图表](chapter.md) · [离线阅读器](index.html) · [复现说明](REPRODUCE.md)','![方法](figures/pipeline.png)','![实测对照](figures/compare.png)','![双基线](figures/dual.png)','![五例](figures/wins.png)','![逐例对应](figures/transfer.png)','## 数据索引',' · '.join('['+s+']('+p+')' for p,s in assets)]
for label,g in groups:
    items=[];options.append('<optgroup label="'+label+'">')
    for key,s in g.items():
        name=key.replace('gen-','')+' '+s
        items.append('['+name+'](figures/'+key+'.png)')
        options.append('<option value="figures/'+key+'.png">'+name+'</option>')
    md+=['## '+label,' · '.join(items)];options.append('</optgroup>')
save('README.md','\n\n'.join(md))
data=''.join('<a href="'+p+'">'+s+'</a>' for p,s in assets)
doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>"""+title+"""</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f9;color:#183349;font:17px/1.95 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}article{max-width:1120px;background:white;margin:auto;padding:34px clamp(18px,5vw,80px) 80px}h1{font-size:clamp(26px,3.1vw,38px);line-height:1.45}p{margin:1em auto;max-width:840px;text-align:justify;overflow-wrap:anywhere}h2,h3{line-height:1.55;scroll-margin-top:80px}h2{font-size:26px;margin:56px 0 15px;border-top:2px solid #136e6c;padding-top:24px}h3{font-size:20px;margin:31px auto 14px;max-width:840px}figure{margin:30px auto}img{width:100%;display:block}figcaption{font-size:15px;color:#455e75;text-align:center;margin:6px 0}a{color:#006c75;text-underline-offset:4px}table{width:100%;border-collapse:collapse;line-height:1.5;font-size:15px;font-variant-numeric:tabular-nums}td,th{text-align:center;border-bottom:1px solid #d7e2e8;padding:10px 7px}td:first-child{text-align:left}th{color:#fff;background:#235264}tbody tr:nth-child(even){background:#f2f7f8}nav{display:flex;flex-wrap:wrap;gap:18px;position:sticky;top:0;background:#fff;border-bottom:1px solid #cedae6;padding:12px 0;z-index:1}nav a{font-size:15px;font-weight:bold;text-decoration:none}.links{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0;font-size:15px}select,button{padding:8px 12px;font:inherit;color:inherit;margin:6px;background:white;border:1px solid #a2bbc9;border-radius:5px}button{cursor:pointer}section{text-align:center;background:#f5f8fb;padding-top:10px}header{font-weight:600;color:#126d6e;letter-spacing:1px;font-size:14px}
@media(max-width:700px){body{font-size:16px}table{font-size:13px;display:block;overflow-x:auto}h2{font-size:21px}td,th{min-width:66px}nav{gap:10px}}@media print{nav,section,.links,.extra{display:none}article{padding:0}body{font-size:12pt}figure,table,tr{break-inside:avoid}h2,h3{break-after:avoid}img{max-height:78vh;object-fit:contain}a{color:inherit;text-decoration:none}}
</style>
<article id="top"><header>单图多视图生成　/　实验与分析</header><h1>"""+title+"""</h1><nav>"""+''.join(nav)+"""<a href="#gallery">逐件图册</a><a href="#data">数据</a><a href="#top">↑</a></nav>"""+'\n'.join(body)+"""
<h2 class="extra" id="gallery">逐件图册</h2><section><button id="prev">上一件</button><select id="sample" aria-label="选择物体">"""+''.join(options)+"""</select><button id="next">下一件</button>
<a id="original" href="figures/gen-H05.png"><img id="panel" src="figures/gen-H05.png" alt="逐件结果"></a></section><h2 id="data" class="extra">数据与复现</h2><div class="links">"""+data+"""</div></article>
<script>
const s=document.querySelector('#sample')
function change(step){s.selectedIndex=(s.selectedIndex+step+s.options.length)%s.options.length;document.querySelector('#original').href=document.querySelector('#panel').src=s.value}
s.onchange=()=>change(0);document.querySelector('#prev').onclick=()=>change(-1);document.querySelector('#next').onclick=()=>change(1)
</script></html>"""
save('index.html',doc)
if '--verify' in sys.argv:
    for f in re.findall(r'(?:href|src|value)="([^"]+)"',doc):
        if not f.startswith(('#','http')):assert Path(f).is_file(),f
    assert len(re.findall('<option ',doc))==61 and doc.count('<figure>')>=14
