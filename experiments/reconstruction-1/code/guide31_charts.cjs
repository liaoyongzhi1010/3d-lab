// Descriptive results, one weight per test input at seed 42. All panels use actual output.
const fs=require('fs'),cp=require('child_process'),path=require('path')
const [root,out]=process.argv.slice(2)
let data=fs.readFileSync(path.join(out,'cases.csv'),'utf8').trim().split(/\r?\n/).map(s=>s.split(','))
const header=data.shift(), entries=data.map(a=>Object.fromEntries(header.map((k,i)=>[k,a[i]]))).filter(x=>x.seed=='42'&&x.family!='diagnostic')
const cases=[...new Set(entries.map(x=>x.case))]
const navy='#17304a',blue='#285ea2',teal='#016959',red='#bd243c',gray='#596c7b'
let svg='',defs=''
const rect=(x,y,w,h,c)=>svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'
const text=(x,y,t,s=20,c=navy,b=500,align='start')=>svg+='<text font-family="PingFang SC,Hiragino Sans GB,Arial,sans-serif" x="'+x+'" y="'+y+'" font-size="'+s+'" fill="'+c+'" font-weight="'+b+'" text-anchor="'+align+'">'+t+'</text>'
function tile(c,n,x,y,w){
 let mesh=n.endsWith('-mesh'),sz=mesh?400:640,idx=mesh?7:0,id=c+n
 defs+='<image id="'+id+'" width="'+(mesh?3200:640)+'" height="'+sz+'" xlink:href="data:image/png;base64,'+fs.readFileSync(path.join(root,c,n+'.png')).toString('base64')+'"/>'
 svg+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" viewBox="'+[idx*sz,0,sz,sz].join(' ')+'" overflow="hidden"><use xlink:href="#'+id+'"/></svg>'
}
function save(file,w,h){
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,'figures',file+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'"><defs>'+defs+'</defs>'+svg+'</svg>'})
 svg='';defs=''
}
rect(0,0,1550,1170,'white')
text(31,51,'三类规则物体   /   14 个输入逐例对照',34,navy,700)
text(1515,49,'种子 42   ·   网格 F-score@0.02   ·   同一重建后端',21,gray,500,'end')
const names=['类别','样例','无引导','原始 SI 引导','校正引导','校正＋掩码','仅代理模型','留一 IoU 变化','GT IoU 变化']
const cx=[76,188,344,530,716,902,1088,1274,1460]
names.forEach((s,i)=>text(cx[i],113,s,21,i==5?teal:navy,600,'middle'))
cases.forEach((c,i)=>{
 let y=134+i*64,find=k=>entries.find(e=>e.case==c&&e.arm==k)
 let x=find('A'),b=find('B'),f=find('fit'),m=find('fitmask'),p=JSON.parse(fs.readFileSync(path.join(root,c,'proxy_metrics.json')))
 rect(18,y,1514,62,i%2?'#ffffff':'#f2f6fa')
 text(cx[0],y+40,({chairs:'椅子',pegs:'球头柱',ladders:'梯子'})[x.family],19,gray,500,'middle')
 text(cx[1],y+40,c,22,navy,650,'middle')
 ;[x.mesh_f,b.mesh_f,f.mesh_f,m.mesh_f,p.fscore].map(Number).forEach((v,j)=>{
  let X=cx[j+2]
  rect(X-76,y+12,152,38,'#e6ebf1')
  rect(X-76,y+12,v*152,38,j==3?'#b5e6d9':j==4?'#dce1e6':'#cfe0f4')
  text(X,y+39,v.toFixed(4),21,j==3?teal:navy,j==3?750:500,'middle')
 })
 ;['raw_loo','raw_gt_iou'].forEach((k,j)=>{
  let d=f[k]-x[k]
  text(cx[j+7],y+39,(d>=0?'+':'')+d.toFixed(4),22,d>0?teal:red,550,'middle')
 })
})
text(30,1075,'最后两列比较校正引导与无引导的原始六视图。留一 IoU 反映视图间轮廓兼容性，GT IoU 反映与真值的接近程度。',21)
text(30,1116,'仅代理模型一列直接评价拟合几何，跳过扩散与重建。W98 的输入只识别出 5 根球头柱，实物有 6 根。',21,gray)
text(30,1153,'三类各自使用匹配的形状及配色假设。该组为受控实验，不估计真实世界成功率。',20,gray)
save('summary',1550,1170)
rect(0,0,1470,1295,'white')
text(25,53,'跨类别复核   /   从输入到最终网格',34,navy,700)
text(1440,52,'种子 42    ·    F-score@0.02',22,gray,450,'end')
;['输入','无引导','原始 SI 引导','校正引导','校正＋掩码','真实网格 GT'].forEach((t,j)=>text(208+227*j,110,t,22,j===4?teal:navy,640,'middle'))
;['W118','W97','W104','W98'].forEach((c,i)=>{
 const y=125+i*270
 text(10,y+105,c,23,navy,650)
 ;['input','A42-mesh','B-mesh','fit-mesh','fitmask-mesh','truth-mesh'].forEach((n,j)=>{
  let x=102+227*j
  tile(c,n,x,y,215)
  if(j>0&&j<5){
   let tag=['','A','B','fit','fitmask'][j]
   const m=entries.find(z=>z.case==c&&z.arm==tag)
   text(x+108,y+245,Number(m.mesh_f).toFixed(4),23,j===4?teal:navy,650,'middle')
  }
 })
})
text(24,1241,'W98 是保留的失败例。分数上升后，代理模型漏掉的球头仍没有可靠恢复。',22,red)
text(24,1278,'校正和掩码使用单张输入拟合的类别几何。所有重建均从同一观察方向渲染，GT 一列来自原始模型。',20,gray)
save('cross',1470,1295)
