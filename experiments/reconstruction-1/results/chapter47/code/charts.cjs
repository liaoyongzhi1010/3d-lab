const fs=require('fs'), cp=require('child_process')
const ink='#142e47',muted='#485f77',teal='#006e6b',purple='#634a91',orange='#b04e1b'
let M=''
function rect(x,y,w,h,col,edge='none',r=12){M+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+col+'" stroke="'+edge+'" stroke-width="1.5"/>'}
function text(x,y,s,z=18,c=ink,b=0,align='start'){M+='<text x="'+x+'" y="'+y+'" font-size="'+z+'" fill="'+c+'" font-weight="'+(b?700:400)+'" text-anchor="'+align+'">'+s+'</text>'}
function wire(d,c=ink,arrow=true){M+='<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="2.6" stroke-linejoin="round" '+(arrow?'marker-end="url(#tip)"':'')+'/>'}
function pic(key,x,y,w,h){let f=fs.readFileSync('raw/H05/'+key+'.png').toString('base64');rect(x,y,w,h,key=='input'?'#888':'#183149','none',0);M+='<image x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" xlink:href="data:image/png;base64,'+f+'"/>'}
function finish(name,W,H){
 const src='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB,sans-serif"><defs><marker id="tip" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L7 4 L0 8" fill="'+ink+'"/></marker></defs>'+M+'</svg>'
 fs.writeFileSync('figures/'+name+'.svg',src)
 cp.execFileSync('rsvg-convert',['-o','figures/'+name+'.png'],{input:src})
 M=''
}
rect(0,0,1420,670,'#f5f8fa','none',0)
text(32,45,'单图共享几何引导的六视图生成',31,ink,1)
text(32,80,'以举手玩偶 H05 为例    /    模型参数冻结，真值仅用于评估。深度按相机顺序排列，彩色参考保留外观。',19,muted)
function card(x,y,w,h,title,colour=ink){
 rect(x,y,w,h,'white','#d4e0e7')
 text(x+w/2,y+37,title,21,colour,1,'middle')
}
function mid(x,y,s,z=17,c=muted){text(x,y,s,z,c,0,'middle')}
card(26,207,182,250,'单张输入')
pic('input',43,260,148,148)
mid(117,437,'前景与相机参数',16)
card(258,133,228,174,'TGS 预测 3DGS',teal)
mid(372,204,'源图灰度与前景掩码')
mid(372,237,'共享一组高斯参数')
mid(372,270,'目标相机投影六次')
card(536,111,246,227,'六视角深度与置信度',teal)
pic('raw',562,166,94,141);pic('confidence',664,166,94,141)
mid(609,329,'深度',15);mid(711,329,'置信度',15)
card(258,390,228,123,'彩色参考分支')
mid(372,458,'前景居中裁剪')
mid(372,485,'图像编码器与 VAE')
card(841,130,266,188,'Depth ControlNet',purple)
mid(974,202,'固定 0.75 为主对照')
mid(974,237,'分时与置信度分时')
mid(974,270,'只调节控制残差的强度')
card(841,390,266,123,'Zero123++ v1.1',purple)
mid(974,458,'3 行 × 2 列联合去噪')
mid(974,485,'36 步，单格 320 × 320')
card(1165,124,225,386,'六视图输出',teal)
pic('P',1182,182,190,285)
mid(1277,494,'一次生成，按行读取',16)
wire('M208 305 H231 V221 H258')
wire('M208 363 H231 V448 H258')
wire('M486 221 H536');wire('M782 221 H841')
wire('M486 450 H841');mid(655,432,'参考图像特征',17)
wire('M974 318 V390');text(990,362,'逐层注入',16,muted)
wire('M1107 451 H1165')
rect(27,555,1364,85,'#e3eef1')
text(51,591,'单独评价',20,teal,1);text(200,591,'六图相互核查',18,ink,1);text(200,620,'MEt3R、轮廓无支持率、部件冲突',17)
text(652,591,'同机位对照真值',18,ink,1);text(652,620,'LPIPS、掩码 IoU',17)
text(997,591,'边界条件',18,ink,1);text(997,620,'正常遮挡、共同错误与失败分开记录',17)
finish('pipeline',1420,670)
const cfg=JSON.parse(fs.readFileSync('samples.json'))
function read(id,arm){return JSON.parse(fs.readFileSync('raw/'+id+'/score_'+arm+'.json')).avg}
function disp(x){return (x>=0?'+':'−')+Math.abs(x).toFixed(4)}
const neg=cfg.conflict.split(' ')
rect(0,0,1320,609,'#f5f8fa','none',0)
text(30,44,'同样的六张深度，视角顺序会改变几何相容性吗？',28,ink,1)
text(30,80,'纵轴为无支持前景像素占比，越低越好。错位组仅交换 V2 和 V4。每个点先平均六个视角。',18,muted)
rect(30,113,1260,432,'white','#dce3ea')
for(let n=0;n<=40;n+=10){let y=488-n*7.8;wire('M91 '+y+' H1262','#e1e8eb',false);text(77,y+6,n+'%',16,muted,0,'end')}
neg.forEach((id,n)=>{
 let x=157+128*n
 for(let [a,off,color] of [['W',-20,orange],['F',20,teal]]){
   let v=read(id,a).err1*100
   rect(x+off-16,488-v*7.8,32,Math.max(v*7.8,.8),color,'none',1)
   text(x+off,479-v*7.8,v.toFixed(1),14,color,1,'middle')
 }
 text(x,517,id,17,ink,1,'middle')
})
rect(911,141,17,17,orange);text(937,156,'交换深度',18,orange)
rect(1065,141,17,17,teal);text(1091,156,'正确顺序',18,teal)
text(32,585,'N24 的叉齿颜色接近背景，分割误差较大。需结合全量结果和敏感性检查判断，橙色柱为人为错位对照。',17,muted)
finish('order',1320,609)
const two=[cfg.dev.split(' '),(cfg.scans+' '+cfg.synth).split(' ')]
if(two.flat().every(i=>fs.existsSync('raw/'+i+'/score_P.json'))){
rect(0,0,1460,896,'#f6f8fb','none',0)
text(27,43,'逐物体配对变化    /    一致性与同机位保真度',28,ink,1)
text(27,77,'每格为后一组减前一组。负数代表该指标下降，绿色表示改善，橙色表示退步。只按物体计数。',18,muted)
two.forEach((list,g)=>{
 const l=21+g*722
 rect(l,109,695,719,'white','#d8e3e6')
 text(l+18,145,g?'补充验证   ·   12 件':'原诊断集   ·   14 件',22,ink,1)
 ;['固定 − 无引导','分时 − 固定','置信度分时 − 固定'].forEach((title,i)=>{
   let x=l+182+i*166
   text(x+79,190,title,17,ink,1,'middle')
   ;['MEt3R','LPIPS'].forEach((t,j)=>text(x+39+j*81,219,t,15,muted,0,'middle'))
 })
 list.forEach((id,n)=>{
   let y=237+n*41
   text(l+16,y+23,id,16,muted,1)
   text(l+77,y+23,cfg.names[id],16,ink)
   ;[['A','F'],['F','T'],['F','P']].forEach(([a,b],i)=>{
     ;['met3r','lpips'].forEach((k,j)=>{
       let x=l+182+i*166+j*81,v=read(id,b)[k]-read(id,a)[k]
       rect(x,y,78,34,v<0?'#dcf1e9':'#fbe8da','none',4)
       text(x+39,y+23,disp(v),15,v<0?teal:orange,0,'middle')
     })
   })
 })
})
text(32,868,'绿色不等于部件修复。请结合原始六视图检查手臂姿态、立柱数、连接和背面纹理。额外种子与三脚凳另列。',17,muted)
finish('pairs',1460,896)
}
