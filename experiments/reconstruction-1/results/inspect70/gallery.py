"""Build the standalone visual audit. Uses a table embedded in the file and local images."""
from pathlib import Path
import csv,json
here=Path(__file__).resolve().parent
rows=list(csv.DictReader((here/'paired.csv').open(encoding='utf-8-sig')))
assert len(rows)==26
for r in rows:
    for d in ['af','figures-data']:
        assert (here/d/(r['id']+'.jpg')).is_file()
text="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三章 · TGS 单图实验</title>
<style>*{box-sizing:border-box}body{background:#f2f6f8;color:#172e46;margin:0;font:15px/1.55 system-ui,"PingFang SC",sans-serif}main{max-width:1480px;margin:auto;padding:22px 30px}h1{font-size:27px;margin:3px 0 10px}b,a,small{color:#006c64}small{font-weight:700;letter-spacing:1px}a{text-underline-offset:3px}p{margin:8px 0}nav{display:flex;flex-wrap:wrap;align-items:center;gap:8px;background:white;border:1px solid #dae2eb;border-radius:12px;padding:12px;position:sticky;top:0;z-index:1}button,select{font:inherit;min-height:40px;color:#172e46;background:white;border:1px solid #bfccd9;padding:6px 12px;border-radius:7px;cursor:pointer}button.on{color:white;background:#006c64;border-color:#006c64}#active{margin-left:auto}section{display:flex;gap:16px;align-items:start}aside{flex:0 0 280px;background:#fff;padding:18px;border:1px solid #dae2eb;border-radius:12px}h2{margin:0 0 8px;font-size:20px}section{margin-top:14px}figure{flex:1;margin:0;min-width:0}img{display:block;width:100%;border-radius:10px;border:1px solid #d9e1e5}#data{font-variant-numeric:tabular-nums}hr{border:0;border-top:1px solid #dae2eb;margin:15px 0}.sub{font-size:14px;color:#455e77}footer{margin-top:14px;display:flex;gap:14px;flex-wrap:wrap}@media(max-width:980px){section{flex-direction:column}aside{flex:0 1 auto;width:100%}main{padding:15px}h1{font-size:22px}#active{margin-left:0}nav{position:static}}</style>
<main><small>第三章　/　26 个物体　·　共用单图输入</small><h1>同一份 TGS 几何，能让六个视角说得通吗？</h1>
<nav><button id="prev" aria-label="上一个">←</button><select id="pick" aria-label="物体"></select><button id="next" aria-label="下一个">→</button><button id="active">六视图与三种子</button><button id="depth">四组深度实验</button><a id="open" target="_blank">放大原图</a></nav>
<section><aside><h2 id="head"></h2><div id="data"></div><hr><b>看图说明</b><p id="note"></p><p class="sub" id="memo"></p><hr><p class="sub">红框用于定位。先排除正常遮挡，再确认能否由同一个静止物体解释。同一处形状在六幅图里都还原错，属于共同偏差。</p></aside>
<figure><a id="view" target="_blank"><img id="plate" alt="TGS 六视图对照"></a></figure></section>
<footer><a href="TGS-pipeline.png">当前流程图</a><a href="paired.csv">26 件配对数据</a><a href="data-summary.csv">几何指标和区间</a><a href="depth-views.csv">逐机位深度误差</a><a href="README.md">实验说明</a></footer></main>
<script>
const rows=__DATA__, el=s=>document.getElementById(s),pick=el('pick');
let mode='af', index=rows.findIndex(r=>r.id==='H05');
const notes={'H05':'V1 和 V5 对照抬手动作。留意种子 123 的 V4、V5 后脑又出现了眼睛。','X214':'看 V1、V2 与 V5 的后腿。补回部分腿与恢复正确步态是两件事。','H19':'看 V2 与 V3 的后脑。共享几何仍可能留下脸部方向错误。','N04':'同看 V1 与 V5。检查镂空椅背有无变成实心板。','X082':'重点看 V2 和 V5 的椅背空隙。','H02':'观察耳朵和尾巴轮廓。彩色输入的深度轮廓更接近真值。','X211':'留意机翼轮廓。TGS 接收彩色后，六机位平均轮廓 IoU 下降。'};
for(const [i,r] of rows.entries())pick.add(new Option(r.id+'　'+r.label,i));
function draw(){
  const r=rows[index],v=k=>Number(r[k]).toFixed(4);pick.value=index;
  el('active').classList.toggle('on',mode==='af');el('depth').classList.toggle('on',mode!=='af');
  el('head').textContent=r.id+'　'+r.label;el('note').textContent=notes[r.id]||'用左右方向键切换物体。可以比较每个种子下 A 和 F 的同一机位。';
  el('data').innerHTML=mode==='af'?'<b>已归档 A → F　/　三种子均值</b><p>MEt3R ↓　'+v('output_met3r_A')+' → '+v('output_met3r_F')+'</p><p>LPIPS ↓　'+v('output_lpips_A')+' → '+v('output_lpips_F')+'</p>两项同时改善　'+r.joint_wins_F_vs_A+' / 3':'<b>新测六机位轮廓 IoU ↑</b>'+['F 灰度固定','K 灰度校准','C 彩色固定','B 彩色校准'].map(a=>'<p>'+a+'　'+v('prior_iou_'+a[0])+'</p>').join('')+'<p>共同区域 Z 误差 ↓<br>灰度 '+v('z_mae_F')+'　彩色 '+v('z_mae_C')+'</p>';
  el('memo').textContent=mode==='af'?'A 为无引导，F 使用灰度 TGS 预测的六视角深度。零件姿态与外观方向分开看。':'只改变 TGS 输入或渲染前景阈值。GT 只用于评分和核对。此页不评估生成结果。';
  el('view').href=el('open').href=el('plate').src=mode+'/'+r.id+'.jpg';
}
function step(s){index=(index+s+rows.length)%rows.length;draw()}
pick.onchange=()=>{index=Number(pick.value);draw()};el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);
el('active').onclick=()=>{mode='af';draw()};el('depth').onclick=()=>{mode='figures-data';draw()};
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))step(e.key==='ArrowRight'?1:-1)};draw()
</script></html>"""
(here/'index.html').write_text(text.replace('__DATA__',json.dumps(rows,ensure_ascii=False)))
