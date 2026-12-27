// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
function u32(n){const out=Buffer.alloc(4);out.writeUInt32BE(n);return out}
function chunk(k,a){const d=Buffer.concat([Buffer.from(k),a]);return Buffer.concat([u32(a.length),d,u32(zlib.crc32(d))])}

let b=[]
const rect=(x,y,w,h,fill,stroke='none',sw=0)=>b.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')
const text=(x,y,s,sz=18,bold=0,col='#163248',a='start')=>b.push('<text x="'+x+'" y="'+y+'" font-size="'+sz+'" fill="'+col+'" text-anchor="'+a+'" font-weight="'+(bold?700:400)+'">'+s+'</text>')
function img(png,x,y,w){b.push('<image x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" xlink:href="data:image/png;base64,'+png+'"/>')}
function save(name,W,H){
 const xml='<svg width="'+W+'" height="'+H+'" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="#f5f8fb"/>'+b.join('')+'</svg>'
 fs.writeFileSync('paper/'+name+'.svg',xml);cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+name+'.png'],{input:xml});b=[]
}




function rows(file){
 const [head,...rest]=fs.readFileSync(file+'.csv','utf8').trim().split('\n')
 return rest.map(line=>Object.fromEntries(head.split(',').map((k,j)=>[k,line.split(',')[j]])))
}

const p=rows('pairs'),c=rows('objects'),col='#08796b',neg='#ab4723',ink='#18364a',gray='#567082'
function bg(d){return +d< -1e-7?'#d5efe8':+d>1e-7?'#fae3da':'#e9eff3'}
function fg(d){return +d< -1e-7?col:+d>1e-7?neg:gray}
const groups=[['repeat','预选复测   /   6 件 × 3 个种子',[42,123,2026]],['add','追加观察   /   输入角度和部件变化',[42,123,2026]],['anchor_all','旧例复测   /   前三个种子来自上一轮',[42,123,2026,2718,31415]]]
let W=1200,Y=109
text(22,39,'每次换种子后，跨视角复核还能赢吗？',27,1)
text(22,77,'各格为复核减去固定引导。上行为 MEt3R，下行为 LPIPS。绿色改善，橙色变差，灰色持平。双胜要求两项同时降低。',17)
for(let [g,title,seeds] of groups){
 const obj=c.filter(r=>r.group===g)
 if(!obj.length)continue
 text(24,Y+22,title,20,1)
 Y+=36
 const left=325,step=148
 text(26,Y+18,'物体',17,1)
 text(1128,Y+18,'双胜',17,1,ink,'middle')
 seeds.forEach((n,j)=>text(left+(j+.5)*step,Y+18,'种子 '+n,16,1,ink,'middle'))
 Y+=28
 obj.forEach((r,j)=>{
  rect(15,Y,1168,62,'#ffffff')
  text(26,Y+37,r.id,17,1);text(90,Y+37,r.name,16)
  text(248,Y+23,'MEt3R',15,0,gray);text(248,Y+51,'LPIPS',15,0,gray)
  seeds.forEach((n,l)=>{
    const a=p.find(z=>z.id===r.id&&+z.seed===n)
    for(let [m,k] of ['met3r_KF','lpips_KF'].entries()){
      const d=+a[k],x=left+l*step
      rect(x,Y+2+m*30,step-4,29,bg(d))
      text(x+step/2-2,Y+23+m*30,(d>0?'+':'')+d.toFixed(5),16,1,fg(d),'middle')
    }
  })
  text(1128,Y+38,r.both+' / '+r.seeds,19,1,+r.both===+r.seeds?col:ink,'middle')
  Y+=66
 })
 Y+=20
}
text(22,Y+16,'每格按一件物体的一整组六视图计分。分数改善不保证手臂完整、灯头分离或齿数正确。',16,0,gray)
save('seeds',W,Y+38)
const scr=p.filter(r=>r.group==='screen').sort((x,y)=>x.met3r_KF-y.met3r_KF)
Y=140
text(22,40,'首轮 13 件物体    /    种子 42',26,1)
text(22,74,'差值为跨视角复核减去固定引导，向左表示改善。两列采用不同尺度。',17)
text(26,Y-24,'物体',18,1)
for(let [k,x,d] of [['MEt3R',423,.09],['LPIPS',905,.010]]){
 text(x,Y-25,k+' ↓',19,1,ink,'middle')
 for(let j of [-1,1])text(x+j*176,Y-25,(j>0?'+':'')+(d*j),16,0,gray,'middle')
}
for(let r of scr){
 rect(15,Y,1170,44,'#ffffff')
 text(27,Y+28,r.id,17,1);text(92,Y+28,r.name,17)
 for(let [k,x,d] of [['met3r_KF',423,.09],['lpips_KF',905,.010]]){
  const a=+r[k],l=x+176*a/d
  rect(x,Y,1,46,'#71889e');rect(Math.min(x,l),Y+20,Math.abs(x-l),4,fg(a))
  b.push('<circle cx="'+l+'" cy="'+(Y+22)+'" r="5" fill="'+fg(a)+'"/>')
  text(x+265,Y+28,(a>0?'+':'')+a.toFixed(5),16,1,fg(a),'end')
 }
 Y+=46
}
text(24,Y+36,'H20 对均值影响最大。全部 13 件的 MEt3R 差为 −0.00447，排除 H20 的敏感性检查为 +0.00227。主表保留 H20。',16,0,gray)
save('overview',W,Y+60)

if(fs.existsSync('contrast/summary.csv')){
const z=rows('contrast/summary')
const sets={all_first:'全部首轮',all_repeat:'多种子复测',unseen_at_lock:'规则锁定后核对',fresh:'新种子 5903'}
let y=125
text(23,39,'同一输入和种子下，改变引导后有什么变化？',26,1)
text(23,75,'两项指标均越低越好。箭头两侧为无引导与固定引导。着色表示与固定引导相比的变化。',17,0,gray)
for(const [g,title] of Object.entries(sets)){
 const r=z.find(q=>q.group===g)
 if(!r)continue
 const x=[374,540,717,903,1107]
 text(24,y+1,title+'   /   '+r.objects+' 个输入，'+r.pairs+' 组',19,1)
 for(let [j,s] of ['无引导 A → 固定 F','跨视角复核 K','加方向检查 R'].entries())text([391,727,932][j],y,s,16,1,ink,'middle')
 y+=16
 for(const [k,name] of [['met3r','MEt3R ↓'],['lpips','LPIPS ↓'],['win','同时优于 F']]){
  rect(16,y,1129,40,'white')
  text(31,y+26,name,17)
  const cell=(a,u)=>{const count=k==='win',v=count?r[a==='K'?'KbothF':'both_F']:r[k+'_'+a],t=v===''?'—':count?v+' / '+r.pairs:(+v).toFixed(5)
    if(!count&&v!=='')rect(u-87,y+1,174,38,bg(+v-Number(r[k+'_F'])))
    text(u,y+26,t,17,1,!count&&v!==''?fg(+v-Number(r[k+'_F'])):ink,'middle')}
  if(k!=='win')text(391,y+26,(+r[k+'_A']).toFixed(5)+'  →  '+(+r[k+'_F']).toFixed(5),17,0,ink,'middle')
  cell('K',727);cell('R',932)
  y+=42
 }
 y+=43
}
text(22,y-2,'每个输入先跨种子平均，再对输入等权。样本组有重叠。5903 生成 A 和 F，按规则决定是否运行 K，未全量复跑 K。',16,0,gray)
save('angle-summary',1160,y+25)
}
