"""Chapter 3. Select previously scored A/F runs and annotate copies of the original renders."""
import os,sys,json,math
from pathlib import Path
from statistics import mean
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
MAC=HERE.parent/'34-固定深度全流程与跨类别验证'
if MAC.exists():
    os.environ.setdefault('CH3_BASELINE',str(MAC))
    os.environ.setdefault('CH3_ARCHIVE',str(MAC/'replay/inspect69/archive'))
SRC=Path(os.getenv('CH3_SCORES',str(HERE.parent/('35-同六视图的两种3DGS重建后端对照' if MAC.exists() else 'inspect78'))))
sys.path.insert(0,str(SRC))
from plate78 import BASE,ARCHIVE,subjects,tiles,font,read,INK,SLATE,TEAL,BLUE,LINE,GEN,NOVEL,digest
from compare78 import mark
from selected78 import reference,label
from overview78 import read as table,export
CASES=[
 ('transfer','Q04-42','玩具快艇','船底重复，红色躯干多出一份','双瓣轮廓收为单船，人偶仍贴着船身。',
  {4:(42,84,275,236),5:(152,117,279,232)}, {4:(35,127,299,270),6:(54,139,177,270)}),
 ('main','X214-123','玩具马','后腿缩短，马蹄悬空','后腿向下延伸，左右腿仍有重叠。',
  {2:(58,105,135,235),5:(172,94,251,223)},{1:(53,115,131,251),3:(43,120,147,248)}),
 ('main','X106-2026','球头立柱','柱间出现细横线','横线减弱，柱间空隙仍然偏窄。',
  {1:(78,150,248,211),5:(90,137,239,210)},{6:(74,139,254,192)}),
 ('main','H05-2026','举手玩偶','输入中抬起的手臂下垂','抬手姿态恢复，手臂偏粗且贴头。',
  {4:(48,37,149,183),5:(53,36,151,158)},{2:(54,55,149,230),4:(48,53,151,225)}),
 ('main','N12-2026','六柱衣架','窄底座向外凸出','底座收窄，顶端球体间距仍偏小。',
  {3:(64,125,232,280),5:(39,114,272,276)},{4:(18,150,270,278)}),
 ('side','Q05-42','玩具消防车','底盘向外伸出多余横杆','横杆消失，车轮和车厢仍不完整。',
  {3:(113,163,246,297)},{3:(158,188,296,251)})]
PAIRS=table(SRC/'backend-pairs.csv')
VIEWS=table(SRC/'backend-views.csv')
def getcase(g,tag):
    entry,_,_,old,_,base=next(q for q in subjects(g) if q[1]==tag)
    oid=entry['id']
    raw=ARCHIVE if g=='main' else old
    gt=old/'gt'/oid
    meta=read(gt/'meta.json')
    score=read(old/'novel'/tag/'metrics.json')
    assert meta['source_verified'] and meta['angles']==score['angles']==NOVEL
    assert meta['input']==digest(base/'input.png') and meta['gt']==digest(base/'GT.png')
    assert meta['rgb']==score['gt']==digest(gt/'novel.png')
    def match(r):return r['split']==g and r['contrast']=='guidance_FS' and r['id']+'-'+r['seed']==tag
    paired,=[r for r in PAIRS if match(r)]
    views=sorted([r for r in VIEWS if match(r)],key=lambda r:int(r['view']))
    assert len(views)==6
    front,=[r for r in table(BASE/'stage-pairs.csv' if g=='main' else old/'front/pairs.csv') if r['id']+'-'+r['seed']==tag]
    pics={}
    for arm,k in [('A','base_'),('F','test_')]:
        folder=old/'fields'/tag
        f=raw/entry[arm][0]
        novel=folder/(arm+'-field.png')
        m=read(folder/(arm+'-field.json'))
        assert m['source']==entry[arm][1]==digest(f)
        assert digest(novel)==m['render']==score[arm]['render'] and score[arm]['ply']==m['ply']
        assert digest(folder/(arm+'-poses.npz'))==score[arm]['poses']
        for metric in ['iou','lpips']:
            vals=[q[metric] for q in score[arm]['views']]
            assert math.isclose(mean(vals),float(paired[k+metric]),abs_tol=1.e-8)
            for row,val in zip(views,vals):assert math.isclose(float(row[k+metric]),val,abs_tol=1.e-8)
        pics['V',arm]=list(tiles(f,False))
        pics['N',arm]=list(tiles(novel,True))
    pics['V','GT']=list(tiles(base/'GT.png',False))
    pics['N','GT']=list(tiles(gt/'novel.png',True))
    return base/'input.png',pics,paired,front,score['F']['ply']
def paste(im,d,x,y,tile,box=None):
    im.paste(tile,(x,y))
    if box:mark(d,x,y,box)
def boat():
    g,tag,name,line,note,v,n=CASES[0]
    inp,pics,r,front,_=getcase(g,tag)
    page=Image.new('RGB',(1390,1615),'white')
    d=ImageDraw.Draw(page)
    def t(x,y,s,z=23,c=SLATE,b=False):label(d,x,y,s,z,c,b)
    t(34,19,'一艘船为什么重建出了两个船底？',44,INK,True)
    t(34,89,'Q04  玩具快艇   /   原始输入方向   /   随机种子 42   /   同一行对比相同机位',25)
    xx=[358,690,1022]
    for x,s,c in zip([32]+xx,['单张输入','A   无引导','F   固定深度引导','GT   对应机位真值'],[INK,SLATE,TEAL,INK]):
        t(x,155,s,25,c,True)
    page.paste(reference(inp,175),(34,209))
    rows=[('V',2,'侧面可见一个船底','观察人偶和船体的位置。'),
          ('V',4,'另一角度出现双船底','无引导图中有两块船底。'),
          ('N',4,'重建后仍有双瓣轮廓','引导后变为单个船体。'),
          ('N',6,'人偶躯干也出现重复','引导后只见一份红色躯干。')]
    for k,(kind,j,a,b) in enumerate(rows):
        y=207+k*332
        dy=y+(181 if k==0 else 69)
        t(32,dy,('生成视图  ' if kind=='V' else '重建新机位  ')+kind+str(j),23,BLUE,True)
        t(32,dy+49,a,24,INK,True);t(32,dy+99,b,21)
        for x,m in zip(xx,('A','F','GT')):
            paste(page,d,x,y,pics[kind,m][j-1],(v if kind=='V' else n).get(j))
        d.line((32,y+325,1342,y+325),fill=LINE,width=2)
    t(32,1550,'两组均使用 FreeSplatter-O。重复减少，但人偶仍贴着船身。V4 与 N4 属于不同机位。',22)
    page.save(HERE/'boat.png')

def namefile(g,tag):
    return (g+'-' if g!='main' else '')+tag

def data(g,tag):
    k=tag.split('-')[0]
    tests=[r for r in PAIRS if r['contrast']=='guidance_FS' and r['id']==k]
    assert len(tests)==(3 if g=='main' else 2)
    for r in tests:
        part=r['split']
        rp=r['id']+'-'+r['seed']
        inp,imgs,pair,front,h=getcase(part,rp)
        assert pair==r
        yield dict(id=k,seed=r['seed'],group=part,selected=int(rp==tag and part==g),both_better=r['both_better'],
            A_met3r=front['A_met3r'],F_met3r=front['F_met3r'],A_gen_lpips=front['A_lpips'],F_gen_lpips=front['F_lpips'],
            A_novel_iou=r['base_iou'],F_novel_iou=r['test_iou'],A_novel_lpips=r['base_lpips'],F_novel_lpips=r['test_lpips'],F_ply_sha256=h)

def sheet(case):
    g,tag,name,line,note,v,n=case
    inp,pics,r,front,ph=getcase(g,tag)
    assert int(r['both_better'])==1
    page=Image.new('RGB',(2368,2384),'white')
    d=ImageDraw.Draw(page)
    def t(x,y,s,size=24,c=SLATE,b=False):label(d,x,y,s,size,c,b)
    t(28,17,name+'   /   '+tag,42,INK,True)
    t(748,23,line+'。'+note,30,INK)
    for b,(kind,angles,boxes) in enumerate([('V',GEN,v),('N',NOVEL,n)]):
        top=106+b*1091
        t(28,top,'01   生成六视图' if not b else '02   最终 3DGS 新机位',31,INK,True)
        for j,(az,el) in enumerate(angles):
            t(404+328*j,top+4,kind+str(j+1)+f'    {az}°  /  {el}°',25,BLUE,True)
        for k,arm in enumerate(['A','F','GT']):
            y=top+60+k*328
            t(29,y+27,['A   无深度引导','F   固定深度引导','GT   对应机位真值'][k],29,[SLATE,TEAL,INK][k],True)
            if b==0 and arm=='A':
                page.paste(reference(inp,175),(30,y+85))
                t(226,y+155,'原始输入',22)
                t(30,y+267,'MEt3R   %.4f'%float(front['A_met3r']),24)
            elif b==0 and arm=='F':
                t(29,y+95,'TGS 共享深度',26)
                t(29,y+144,'Depth ControlNet   0.75',24)
                t(29,y+209,'MEt3R   %.4f'%float(front['F_met3r']),24)
            elif k==2:
                t(29,y+106,'真值只用于评估',24)
                t(29,y+161,('开发集' if g=='main' else '原始输入方向' if g=='transfer' else '输入方向转 90°')+'  ·  种子 '+tag.split('-')[1],22)
            else:
                key='base_' if k==0 else 'test_'
                t(29,y+96,'FreeSplatter-O',27)
                t(29,y+151,'IoU       %.4f'%float(r[key+'iou']),25)
                t(29,y+203,'LPIPS    %.4f'%float(r[key+'lpips']),25)
            for j,im in enumerate(pics[kind,arm]):paste(page,d,375+j*328,y,im,boxes.get(j+1))
    t(28,2270,'V 是生成视角，N 是从重建后的 3DGS 渲染的新角度。每组按列对照，红框标出相同画面区域。',24)
    t(28,2316,'MEt3R 反映生成图之间的一致性。IoU 和 LPIPS 是六个新机位的均值。图片按重建效果选取，全部对照见明细表。',23)
    page.save(HERE/'plates'/(namefile(g,tag)+'.jpg'),quality=96,subsampling=0,optimize=True)

def summary(items,title,path):
    page=Image.new('RGB',(1536,1325),'white')
    d=ImageDraw.Draw(page)
    def t(x,y,s,size=24,c=SLATE,b=False):label(d,x,y,s,size,c,b)
    t(30,19,title,43,INK,True)
    t(30,92,'同一物体、种子和新机位    /    两组都使用 FreeSplatter-O    /    红框标出同一区域',25)
    for x,s,c in zip([30,512,846,1180],['输入图与观察部位','A   无引导重建','F   深度引导重建','GT   真值'],[INK,SLATE,TEAL,INK]):
        t(x,153,s,27,c,True)
    for i,c in enumerate(items):
        g,tag,name,line,note,v,n=c
        inp,pics,r,front,_=getcase(g,tag)
        y=206+i*344
        j=next(iter(n))
        page.paste(reference(inp,165),(30,y+8))
        t(220,y+14,name,30,INK,True)
        t(220,y+69,tag+'  ·  N'+str(j),23,BLUE)
        t(220,y+118,'IoU  %.3f → %.3f'%(float(r['base_iou']),float(r['test_iou'])),22)
        t(30,y+190,line,25,INK,True);t(30,y+242,note,22,TEAL)
        for x,a in zip([512,846,1180],['A','F','GT']):paste(page,d,x,y,pics['N',a][j-1],n[j])
        d.line([30,y+331,1500,y+331],fill=LINE,width=2)
    t(30,1255,'IoU 为六个新机位的平均值。此页是人工选择的定性示例，全部原图、生成视角和新机位均另存。',23)
    page.save(HERE/path)
def run():
    (HERE/'plates').mkdir(exist_ok=True)
    rows=[]
    for case in CASES:
        sheet(case)
        rows.extend(data(*case[:2]))
    export(HERE/'audit.csv',rows)
    export(HERE/'selection.csv',[dict(**next(r for r in rows if r['id']==tag.split('-')[0] and r['selected']),
         label=name,focus=line,caveat=note,V=json.dumps(v),N=json.dumps(n),plate='plates/'+namefile(g,tag)+'.jpg') for g,tag,name,line,note,v,n in CASES])
    summary(CASES[:3],'最终 3DGS 对照   /   重复、缺失与多余连接','structure.png')
    summary(CASES[3:],'最终 3DGS 对照   /   姿态、底座与底盘','more.png')

def gallery():
    rows=table(HERE/'selection.csv')
    more=table(HERE/'audit.csv')
    assert len(more)==16 and len(rows)==6
    content=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · 六组补充重建对照</title><style>
body{margin:0;color:#163146;background:#f1f5f7;font:16px/1.72 system-ui,"PingFang SC",sans-serif}
main{margin:auto;max-width:1410px;padding:1.5rem 3%}h1{margin:.4em 0;font-size:clamp(24px,3.3vw,38px)}
a{color:#165685}nav{display:flex;flex-wrap:wrap;gap:9px;margin-top:16px}nav a{padding:6px 13px;background:white;border:1px solid #cad8e2;border-radius:7px;text-decoration:none}
nav a.active{background:#155d62;color:white}article{padding:1rem 2%;background:white;border-radius:12px;margin:1rem 0}
article img{width:100%;height:auto}p{margin:8px 0}h2{margin:5px 0;font-size:21px}
.wrap{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e0e7ed}
th{color:#215873}small{color:#475e70}tr.sel{background:#e8f5f3}
</style><main><small>第三章　/　36　·　FreeSplatter-O</small>
<h1>从生成六视图到最终 3DGS</h1>
<p>两组重建共用同一个后端。A 为无引导的 Zero123++，F 使用 TGS 预测的六张深度图，控制强度为 0.75。红框标出同一机位的对应位置。点击图片可查看原尺寸。</p>
<nav><a href="#boat">快艇局部</a>''']
    for i,r in enumerate(rows):content.append(f'<a href="#s{i}">{r["label"]}</a>')
    content.append('''<a href="#all">全部展开</a></nav>
    <article id="boat"><h2>快艇的船底和人偶出现重复</h2><p>比较生成视图 V2 和 V4，再看新机位 N4 和 N6。船体与人偶的间距仍未完全恢复。</p><a href="boat.png"><img src="boat.png" alt="快艇局部对照"></a></article>''')
    def f(rr,k):return f"{float(rr['A_'+k]):.4f} → {float(rr['F_'+k]):.4f}"
    for i,r in enumerate(rows):
        content.append(f"""<article id="s{i}"><h2>{i+1}　{r['label']}　{r['id']}　·　种子 {r['seed']}</h2>
        <p>{r['focus']}。{r['caveat']}</p><a href="{r['plate']}"><img loading="lazy" src="{r['plate']}" alt="{r['label']} 生成和重建完整对照"></a>
        <div class="wrap"><table><thead><tr><th>输入 / 种子</th><th>生成 MEt3R ↓</th><th>重建 IoU ↑</th><th>重建 LPIPS ↓</th><th>重建两项均改善</th></tr></thead><tbody>""")
        for q in more:
            if q['id']!=r['id']:continue
            mode={'main':'开发集','transfer':'原方向','side':'转 90°'}[q['group']]
            content.append(f"""<tr class="{'sel' if int(q['selected']) else ''}"><td>{mode} · {q['seed']}</td>
            <td>{f(q,'met3r')}</td><td>{f(q,'novel_iou')}</td><td>{f(q,'novel_lpips')}</td><td>{'是' if int(q['both_better']) else '否'}</td></tr>""")
        content.append('</tbody></table></div><small>浅绿色行为图示条件。数值按 A → F 排列，重建分数是六个新机位的均值。</small></article>')
    content.append('''<p>展示样本按结果选取，完整开发集含 26 件物体。两件新增扫描物体只有种子 42 的两个输入方向。局部改善不保证每个机位结构完全正确。</p>
<p><a href="audit.csv">16 组复核数据</a>　<a href="selection.csv">样本与标注</a>　<a href="structure.png">重建局部一</a>　<a href="more.png">重建局部二</a>　<a href="README.md">复现说明</a></p>
<script>
function show(){
const hash=location.hash||'#boat';
for(const a of document.querySelectorAll('nav a'))a.classList.toggle('active',a.hash===hash);
for(const a of document.querySelectorAll('article'))a.hidden=hash!=='#all'&&hash!=='#'+a.id;
scrollTo(0,0)}
onhashchange=show;show()
</script></main></html>''')
    (HERE/'index.html').write_text(''.join(content))
def check_models():
    for row in table(HERE/'selection.csv'):
        part=row['group'] if row['group']!='main' else '.'
        f=HERE/'models'/part/'fields'/(row['id']+'-'+row['seed'])/'F.ply'
        assert digest(f)==row['F_ply_sha256'],f
        print('Matched',f.relative_to(HERE))
if __name__=='__main__':
    boat()
    run()
    gallery()
    if '--check-models' in sys.argv:check_models()
