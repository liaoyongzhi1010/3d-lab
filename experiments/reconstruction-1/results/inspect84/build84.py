"""Build identical Markdown, portable HTML (embedded images), and native XML streams."""
from chapter84 import *
setup();results();refs()
md=['# '+title];xml=[];out=[];toc=[];idx=0;nt=0;nf=0;flags={}
repo='https://github.com/liaoyongzhi1010/3d-lab/blob/'+os.getenv('CHAPTER_COMMIT','codex/chapter3')+'/experiments/reconstruction-1/results/inspect84/'
def web(path):return path if path.startswith('https://') else repo+path
def e(s):return html.escape(str(s),quote=False)
def linkx(label,path):return '<a href="'+html.escape(web(path))+'">'+e(label)+'</a>'
def table(rows):
    for i,row in enumerate(rows):
        assert len(row)==len(rows[0])
        yield '| '+' | '.join(str(x).replace('|','/').replace('\n',' ') for x in row)+' |'
        if i==0:yield '| '+' | '.join(['---']*len(row))+' |'
def win(f):
    s=P(f).read_text();assert '<image' not in s and '<script' not in s
    return '<whiteboard type="svg">'+s.strip()+'</whiteboard>'
def draw(f,title,desc):
    png='image/svg+xml' if f.endswith('.svg') else 'image/png'
    data='data:'+png+';base64,'+base64.b64encode(P(f).read_bytes()).decode()
    out.append('<figure><img loading="lazy" tabindex="0" src="'+data+'" alt="'+e(title)+'"><figcaption><strong>'+e(title)+'</strong>　'+e(desc)+'</figcaption></figure>')
for tp,*q in blocks:
    if tp=='slot':
        flags[q[0]]=len(xml)
    elif tp=='key':
        md.append('> **'+q[0]+'**');xml.append('<callout emoji="💡" background-color="light-blue" border-color="blue"><p>'+e(q[0])+'</p></callout>');out.append('<aside>'+e(q[0])+'</aside>')
    elif tp in ('h1','h2'):
        text=q[0];idx+=1
        if tp=='h1':toc.append('<a href="#part'+str(idx)+'">'+e(text.split('　',1)[0] if text.startswith('3.') else '参考资料')+'</a>')
        xml.append(f'<{tp}>{e(text)}</{tp}>');md.append('#'*(int(tp[1])+1)+' '+text)
        tag='h'+str(int(tp[1])+1);out.append(f'<{tag} id="part{idx}">{e(text)}</{tag}>')
    elif tp=='p':
        a='<p>'+e(q[0])+'</p>';xml.append(a);out.append(a);md.append(q[0])
    elif tp=='eq':
        xml.append('<p><latex>'+e(q[1])+'</latex></p>');out.append('<div class="math">'+e(q[0])+'</div>');md.append('$$\n'+q[1]+'\n$$')
    elif tp=='link':
        text,path=q
        if not path.startswith('https://'):assert path in ('protocol.md','README.md') or P(path).is_file(),path
        xml.append('<p>'+linkx(text,path)+'</p>')
        if path=='README.md':
            out.append('<p><a class="primary" href="gallery/index.html">查看 78 组完整六视图与重建图库 ↗</a></p>')
        else:
            md.append('['+text+']('+path+')')
            out.append('<p class="res">'+linkx(text,path)+'</p>')
    elif tp=='table':
        cap,cols,body,width=q;nt+=1;label=f'表 3-{nt}　{cap}'
        x='<table><colgroup>'+''.join(f'<col width="{w}"/>'for w in width)+'</colgroup><thead><tr>'+''.join('<th background-color="light-gray"><p><b>'+e(c)+'</b></p></th>' for c in cols)+'</tr></thead><tbody>'
        assert len(body)>0
        x+=''.join('<tr>'+''.join('<td><p>'+e(t)+'</p></td>' for t in row)+'</tr>' for row in body)+'</tbody></table>'
        xml+=['<p><b>'+e(label)+'</b></p>',x];md+=['**'+label+'**','\n'.join(table([cols]+body))]
        out.append('<section><strong>'+e(label)+'</strong><div class="tablebox">'+re.sub(r'<colgroup>.*?</colgroup>','',x)+'</div></section>')
    elif tp=='board':
        xml.append(win(q[0]))
        subject='按物体与种子统计的改善比例' if 'wins' in q[0] else '几何前端的轮廓与深度精度'
        md.append(f'![{subject}]({q[0]})');draw(q[0],subject,'')
    elif tp=='fig':
        f,caption,desc=q;nf+=1;text=f'图 3-{nf}　{caption}'
        if f=='figs/motivation.png':xml.append(win('figs/motivation.svg'))
        if f=='figs/pipeline.png':flags['route']=len(xml)
        xml.append('<p><b>'+linkx(text,f)+'</b>　'+e(desc)+'</p>')
        out_title=text;md+=['!['+caption+']('+f+')','**'+text+'**　'+desc];draw(f,out_title,desc)
    else:raise ValueError(tp)
xml+=['<h1>附录　早期构思图</h1>','<p>保留最初绘制的两张画板，便于回看研究思路。方法和实验设置以 3.2 至 3.6 节为准。</p>']
dest=P('export');dest.mkdir(exist_ok=True)
def emit(name,blocks):
    x='\n'.join(blocks)
    fromstring('<doc>'+x+'</doc>')
    (dest/(name+'.xml')).write_text(x)
emit('first',xml[:flags['route']])
emit('second',xml[flags['route']:])
emit('front',xml[flags['front']:flags['endfront']])
emit('flat',xml[flags['flat']:flags['endflat']])
emit('chapter',xml[:flags['route']]+[P('route.xml').read_text()]+xml[flags['route']:])
(dest/'map.json').write_text(json.dumps(flags))
P('README.md').write_text('\n\n'.join(md)+'\n')
css="""
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:4.2rem}body{margin:auto;color:#1a354b;background:#f5f8fb;font:17px/1.92 -apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif}
main,header,nav{margin:auto;max-width:1180px;padding:28px 6vw;background:white}header{padding-top:56px;background:#102f48;color:white}
nav{position:sticky;top:0;z-index:2;display:flex;gap:24px;overflow:auto;padding-top:11px;padding-bottom:11px;background:#e7eff6;font-size:15px}
nav a{flex-shrink:0;color:#194c72;font-weight:650}h1{font-size:clamp(24px,3vw,36px);line-height:1.45;margin:10px 0 20px}header small{color:#99e3db;letter-spacing:2px}
h2{color:#093959;border-top:3px solid #299184;padding-top:15px;line-height:1.5;margin-top:60px;font-size:26px}
h3{margin-top:38px;font-size:21px;line-height:1.55}p{margin:16px auto}aside{border-left:4px solid #168278;background:#ecf7f4;padding:18px 22px;margin:1em auto}
a{color:#105e97;text-underline-offset:4px}.primary{background:#0c756c;color:white;padding:12px 22px;border-radius:6px;display:inline-block;text-decoration:none}
figure,section{margin:30px 0 38px;break-inside:avoid}.math{font-family:Georgia,serif;background:#f1f6fa;padding:16px;text-align:center;font-size:22px;overflow:auto}
img{display:block;width:100%;cursor:zoom-in;border:1px solid #e1e9ee;border-radius:6px}figcaption{color:#426178;line-height:1.7;font-size:15px;margin:10px 0 0}strong{color:#123b57}
.tablebox{overflow:auto}table{margin-top:12px;border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums;line-height:1.55}
table p{margin:0}th,td{text-align:left;padding:11px;border-bottom:1px solid #d9e5ea;min-width:84px}td:first-child{min-width:132px;color:#143f59;font-weight:600}
tr:nth-child(even){background:#f5f9fb}th{color:#fff;background:#194958}.res{font-size:15px;margin:8px auto}
dialog{padding:8px;max-width:99vw;max-height:98vh;border:none;border-radius:6px}dialog::backdrop{background:#001929df}dialog img{max-height:92vh;object-fit:contain;border:0;cursor:zoom-out}dialog img.full{width:auto;max-height:none}dialog button{position:fixed;top:3%;right:3%;border:0;padding:10px 19px;background:#153e55;color:#fff;border-radius:4px;cursor:pointer}
@media(max-width:720px){body{font-size:16px}header,main,nav{padding-left:4.5vw;padding-right:4.5vw}figure{margin:20px 0}td,th{min-width:112px}.math{font-size:16px}h2{font-size:22px}}
@media print{nav,dialog,.primary{display:none}body,main{background:white;font-size:11pt}main{padding:0}header{color:#173455;padding:10px}h2,h3{break-after:avoid}table,figcaption{font-size:9pt}th{color:black}a{color:inherit;text-decoration:none}}
"""
js="""const d=document.querySelector('dialog'),big=d.querySelector('img');for(const i of document.querySelectorAll('figure img')){const zoom=()=>{big.src=i.src;big.alt=i.alt;big.className='';d.showModal()};i.onclick=zoom;i.onkeydown=e=>{if(e.key==='Enter')zoom()}}big.onclick=()=>big.classList.toggle('full');d.onclick=e=>{if(e.target!==big)d.close()}"""
page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+css+'</style><body><header><small>单图三维重建　/　实验与方法</small><h1>'+title+'</h1>26 件物体　·　78 对实验　·　六个生成机位与六个重建新机位</header><nav>'+''.join(toc)+'</nav><main>'+''.join(out)+'</main><dialog><img alt=""><button>关闭　Esc</button></dialog><script>'+js+'</script></body></html>'
P('第三章图文阅读版.html').write_text(page)
print(nt,'tables',nf,'figures',len(xml),'blocks',len(page),'html bytes',flags)

