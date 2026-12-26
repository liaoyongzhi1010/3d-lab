// Use only observed input files and measured paired differences.
const fs=require('fs'),cp=require('child_process'),path=require('path')
const old=process.argv[2]||'../chapter47/raw'
const read=f=>JSON.parse(fs.readFileSync(f))
const d=read('samples.json')
const samples=(d.dev+' '+d.scans+' '+d.synth).split(' ')
const rows=fs.readFileSync('delta.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(','))
const fields=fs.readFileSync('delta.csv','utf8').split('\n')[0].split(',')
const pos=fields.indexOf('met3r_D_minus_F')
const both=fields.indexOf('better_F_both')
const row=id=>rows.find(r=>r[0]===id)
const cell=182,heading=101
function run(dest,w,h,b){
 const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="#f3f6fa"/>'+b.join('')+'</svg>'
 cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+dest+'.png'],{input:svg})
}
let b=[]
function t(x,y,s,z=17,c='#17324b',bold=0,a='start'){b.push('<text x="'+x+'" y="'+y+'" font-size="'+z+'" font-weight="'+(bold?700:400)+'" text-anchor="'+a+'" fill="'+c+'">'+s+'</text>')}
function rect(x,y,w,h,c,r=0){b.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+c+'"/>')}
t(20,36,'26 个物体  /  输入图与逐例指标变化',26,'#17324b',1)
t(20,66,'绿色标记表示纯分歧引导相对固定引导的两项分数都降低。标记仅反映指标，每张六视图仍需核对结构。',17)
for(let j=0;j<samples.length;j++){
 const id=samples[j],r=row(id),col=j<14?j%7:(j-14)%7,line=(j<14?0:2)+Math.floor((j<14?j:j-14)/7)
 const x=18+cell*col,y=heading+line*186+(j>=14?38:0)
 if(j===0||j===14)t(x,y-10,j===0?'诊断组 · 14 例':'补充组 · 12 例',15,'#4a647f',1)
 rect(x,y,173,173,'white',6);rect(x+3,y+3,167,136,'#818181',4)
 b.push('<image x="'+(x+18)+'" y="'+(y+3)+'" width="136" height="136" xlink:href="data:image/png;base64,'+fs.readFileSync(path.join(old,id,'input.png')).toString('base64')+'"/>')
 t(x+8,y+161,id+'  '+d.names[id],14,'#193b55',1)
 if(+r[both])rect(x+151,y+149,13,13,'#028467',6.5)
}
rect(928,697,356,172,'#193b55',10)
t(952,739,'纯分歧  D   相对   固定  F',19,'#e7f4ff',1)
t(952,775,'MEt3R 下降       '+rows.filter(r=>+r[pos]<0).length+' / 26',18,'#fefefe')
t(952,808,'LPIPS 下降        '+rows.filter(r=>+r[pos+1]<0).length+' / 26',18,'#fefefe')
t(952,840,'两项同时下降      '+rows.filter(r=>+r[both]).length+' / 26',18,'#58e5c2',1)
run('catalog',1307,894,b)
b=[]
t(20,40,'相同输入、相同种子下的逐例差值',26,'#193b55',1)
t(20,72,'纯分歧引导 D 减去固定引导 F。向左为改善，向右为退化。两种指标的横轴范围不同。',17)
t(463,114,'MEt3R 差值',19,'#193b55',1,'middle');t(993,114,'LPIPS 差值',19,'#193b55',1,'middle')
const center=[453,977],scale=[.09,.007]
for(let j=0;j<26;j++){
 const r=rows[j],y=154+32*j+(j>=14?18:0)
 if(j%2===0)rect(14,y-22,1260,31,'white')
 if(j===14)rect(15,y-34,1255,1,'#93a5b8')
 t(25,y,r[0]+'   '+r[1],15)
 for(let k=0;k<2;k++){
 const d=+r[pos+k],w=Math.abs(d)/scale[k]*186,neg=d<0
 rect(center[k]-(neg?w:0),y-14,Math.max(w,0.35),14,neg?'#168270':'#d57541',1)
 rect(center[k],y-22,1,31,'#a2b2c4')
 t(center[k]+210,y,(d>0?'+':'')+d.toFixed(5),14,'#293d50')
 }}
run('changes',1294,1001,b)
b=[]
t(20,39,'局部控制优先减弱了哪些区域？',25,'#193b55',1)
t(20,68,'第 5–36 步按实际时长平均。黄色越亮，数值越大。仅用于定位诊断，GT 不进入推理。',17)
const obj=read('maps.json'),n=235
;['TGS 前景','开关深度后的分歧','实际降权比例','真实前景 GT'].forEach((s,j)=>t(134+n*(j+.5),105,s,17,'#193b55',1,'middle'))
for(const [j,[i,v]] of [['X082',2],['X082',5],['N10',1],['N10',5]].entries()){
 let q=obj[i+v],y=122+n*j
 t(18,y+100,i+' · V'+v,17,'#193b55',1)
 for(let k=0;k<4;k++){
 const x=134+n*k
 rect(x,y,n-5,n-5,'#132c43')
 if(k===3){
 const im=fs.readFileSync(path.join(old,i,'gt-mask.png')).toString('base64')
 b.push('<svg x="'+x+'" y="'+y+'" width="230" height="230" viewBox="'+[(v-1)%2*320,Math.floor((v-1)/2)*320,320,320].join(' ')+'"><image width="640" height="960" xlink:href="data:image/png;base64,'+im+'"/></svg>')
 }else{
 for(let p=0;p<1600;p++){
 if(!q.fg[p])continue
 const val=Math.max(0,Math.min(1,[1,q.rel[p]/2,q.risk[p]/.8][k]))
 const c=[40+val*215,86+val*135,143-val*91].map(Math.round)
 rect(x+p%40*5.75,y+Math.floor(p/40)*5.75,5.85,5.85,k===0?'#f1f6fa':'rgb('+c+')')
 }}}
}
t(20,1085,'前景按每个 8×8 区域内的前景占比 ≥ 25% 确定。分歧与降权热图上限为 2 和 0.8。',16)
run('gates',1098,1110,b)
