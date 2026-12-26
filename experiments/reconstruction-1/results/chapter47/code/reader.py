from pathlib import Path
import json,os,html,re,csv,sys
os.chdir(Path(__file__).resolve().parents[1])
cfg=json.load(open('samples.json'))
def render(url=''):
    xml=bool(url)
    out=[]
    def rich(t):
        t=html.escape(t,quote=False)
        t=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',t)
        def link(m):
            label,dest=m.groups()
            if not dest.startswith('https://'):
                assert Path(dest).is_file(),dest
                dest=url+dest
            return '<a href="'+dest+'">'+label+'</a>'
        return re.sub(r'\[(.*?)\]\((.*?)\)',link,t)
    table=False;index=0
    for line in (Path('README.md').read_text()+'\n\n').splitlines():
        if table and not line.startswith('|'):
            out.append('</tbody></table>'+('' if xml else '</div>'))
            table=False
        if line.startswith('|'):
            if line.startswith('|---'):continue
            vals=line.strip('|').split('|')
            cell='td' if table else 'th'
            if not table:out.append(('' if xml else '<div class="scroll">')+'<table><thead>')
            out.append('<tr>'+''.join('<'+cell+'><p>'+rich(v.strip())+'</p></'+cell+'>' for v in vals)+'</tr>')
            if not table:out.append('</thead><tbody>')
            table=True
        elif line.startswith('#'):
            head,title=line.split(' ',1)
            n=len(head);attr=''
            if n==2:
                index+=1
                if not xml:attr=' id="s'+str(index)+'"'
            out.append('<h'+str(n)+attr+'>'+rich(title)+'</h'+str(n)+'>')
        elif line.startswith('!['):
            name,src=line[2:-1].split('](')
            assert Path(src).is_file()
            if xml:out.append('<p><a href="'+url+src+'">'+name+'</a></p>')
            else:out.append('<figure><a href="'+src+'"><img loading="lazy" src="'+src+'" alt="'+name+'"></a><figcaption>'+name+'</figcaption></figure>')
        elif line:out.append('<p>'+rich(line)+'</p>')
    assert index==6
    return '\n'.join(out)
if len(sys.argv)>1:
    print(render(sys.argv[1].rstrip('/')+'/'))
    sys.exit()
sections=['dev','scans','synth','repeat']
items={}
for k,t in zip(sections,['诊断','扫描','合成','复测']):
    for id in cfg[k].split():
        assert Path('figures',id+'.png').is_file()
        d=Path('raw')/id
        items[id]=dict(label=t+' · '+id+' · '+cfg['names'][id.split('s')[0]]+' · 种子 '+str(json.load((d/'source.json').open())['seed']),rows=[])
for r in csv.DictReader(open('tables/cases.csv',encoding='utf-8-sig')):
    items[r['id']]['rows'].append([r['arm']]+[round(float(r[k]),6) for k in ['met3r','lpips','iou','err1']])
assert len(items)==32 and sum(len(v['rows']) for v in items.values())==169
s="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第三章 · 六视图几何一致性实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f9;color:#142e47;font:17px/1.83 system-ui,sans-serif}main,nav div{max-width:1140px;margin:auto}nav{position:sticky;top:0;z-index:2;background:#122b43;color:white}nav div{padding:12px 20px;display:flex;align-items:center;gap:20px;overflow:auto;white-space:nowrap}nav a{font-size:15px;color:#e1ebf5;text-decoration:none}nav b{margin-right:auto}main{background:white;padding:22px 5% 68px}a{color:#086966;text-underline-offset:4px}h1,h2,h3{line-height:1.46;scroll-margin-top:76px}h1{font-size:clamp(26px,3vw,37px)}h2{padding-top:21px;border-top:1px solid #d9e5eb;color:#006968;font-size:25px;margin-top:48px}h3{font-size:21px;margin-top:36px}figure{margin:24px 0}figcaption{font-size:14px;color:#556d84}img{display:block;width:100%;height:auto}table{width:100%;border-collapse:collapse;font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:10px 12px;min-width:76px;border-bottom:1px solid #dee8ed}td p,th p{margin:0}th{background:#16364e;color:white}tr:nth-child(even){background:#f3f7fa}.scroll{overflow:auto}button,select{font:inherit;padding:7px 13px;border:1px solid #c0d3dc;border-radius:7px;background:#f4f9fc;color:#12324c}button{cursor:pointer}#bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}#bar select{max-width:100%}#score a{white-space:nowrap}#check{scroll-margin-top:65px}small{color:#516981}#sheet{margin:16px 0}summary{cursor:pointer}details{background:#edf6f5;padding:12px 16px}aside{margin-top:28px}
@media print{body,main{padding:0;background:white;font-size:11pt}nav,#check,aside{display:none}h2,h3{break-after:avoid}table,figure,tr{break-inside:avoid}img{max-height:75vh;object-fit:contain}td,th{font-size:9pt;padding:5px;color:black}a{color:inherit}}
</style>
<nav><div><b>03　六视图实验</b><a href="#s1">问题</a><a href="#s2">流程</a><a href="#s3">方法</a><a href="#s4">设置</a><a href="#s5">结果</a><a href="#s6">结论</a><a href="#check">逐例图册 ↘</a></div></nav>
<main>"""+render()+"""
<section id="check"><h2>逐例图册 · 32 组输入与种子</h2>
<div id="bar"><button id="prev">← 上一组</button><select id="sel" aria-label="样本"></select><button id="next">下一组 →</button><small id="num"></small></div>
<small>点击对照图查看原尺寸。表内方法名打开未加框的六视图，最右列打开几何核查图。无支持率按百分比显示。</small>
<a id="full"><img id="sheet" alt="同机位六视图"></a>
<div class="scroll"><table><thead><tr><th>原图</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>IoU ↑</th><th>无支持率 ↓</th></tr></thead><tbody id="score"></tbody></table></div>
<p id="links"></p><aside><a href="tables/summary.csv">分组均值</a> · <a href="tables/paired.csv">配对区间</a> · <a href="tables/views.csv">逐视角</a> · <a href="REPRODUCE.md">复跑指南</a> · <a href="#">回到顶部 ↑</a></aside></section></main>
<script>
const data="""+json.dumps(items,ensure_ascii=False)+"""
const ids=Object.keys(data),$=id=>document.getElementById(id),sel=$('sel'),names={A:'无引导',F:'固定 0.75',T:'分时',P:'置信度分时',GT:'真值',W:'错位对照'}
ids.forEach(id=>sel.add(new Option(data[id].label,id)))
const link=(href,title)=>'<a href="'+href+'">'+title+'</a>'
function show(){
 const id=sel.value,raw='raw/'+id+'/'
 $('num').textContent=(ids.indexOf(id)+1)+' / '+ids.length
 $('sheet').src=$('full').href='figures/'+id+'.png'
 $('score').innerHTML=data[id].rows.map(([a,m,l,i,e])=>'<tr><td>'+link(raw+a+'.png',names[a])+'</td><td>'+m.toFixed(5)+'</td><td>'+l.toFixed(5)+'</td><td>'+i.toFixed(5)+'</td><td>'+link(raw+a+'-support.png',(e*100).toFixed(2)+'%')+'</td></tr>').join('')
 $('links').innerHTML=[['input.png','输入原图'],['raw.png','六视角深度'],['confidence.png','置信度'],['source.json','种子和来源'],['GT-extract.png','真值分割核查']].map(([path,t])=>link(raw+path,t)).join('　')
}
function move(n){sel.selectedIndex=(sel.selectedIndex+n+ids.length)%ids.length;show()}
sel.onchange=show;$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1)
document.addEventListener('keydown',e=>{if(e.target!==sel&&['ArrowLeft','ArrowRight'].includes(e.key)){move(e.key==='ArrowLeft'?-1:1);$('check').scrollIntoView()}})
show()
</script></html>"""
Path('index.html').write_text(s)
