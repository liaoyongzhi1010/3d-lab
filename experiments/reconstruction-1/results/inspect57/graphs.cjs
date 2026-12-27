// Quantitative graphics from unedited float depth buffers. Requires Node.js 25, unzip and rsvg-convert.
const fs=require('fs'),cp=require('child_process'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto')
let b=[]
const rect=(x,y,w,h,fill,stroke='none',sw=0)=>b.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')
const text=(x,y,s,sz=18,bold=0,col='#163248',a='start')=>b.push('<text x="'+x+'" y="'+y+'" font-size="'+sz+'" fill="'+col+'" text-anchor="'+a+'" font-weight="'+(bold?700:400)+'">'+s+'</text>')
function img(png,x,y,w){b.push('<image x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" xlink:href="data:image/png;base64,'+png+'"/>')}
function save(name,W,H){
 const xml='<svg width="'+W+'" height="'+H+'" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="#f5f8fb"/>'+b.join('')+'</svg>'
 cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+name+'.png'],{input:xml});b=[]
}



const mid=(x,y,s,sz=18,bold=0,col='#163248')=>text(x,y,s,sz,bold,col,'middle')
function line(points,color='#2a657c',dotted=false,arrow=true,w=2.3){
 b.push('<polyline fill="none" stroke="'+color+'" stroke-width="'+w+'" '+(dotted?'stroke-dasharray="7,5" ':'')+'points="'+points.map(p=>p.join(',')).join(' ')+'"/>')
 if(arrow){
  let [x,y]=points.at(-1),[u,v]=points.at(-2),a=Math.sign(x-u),c=Math.sign(y-v)
  b.push('<polygon fill="'+color+'" points="'+[[x,y],[x-12*a+6*c,y-12*c+6*a],[x-12*a-6*c,y-12*c-6*a]].map(p=>p.join(',')).join(' ')+'"/>')
 }
}
function block(cx,w,title,s,t,fill='#ffffff',stroke='#aac4d5'){
 rect(cx-w/2,108,w,114,fill,stroke,1.6)
 mid(cx,141,title,21,1);mid(cx,174,s);mid(cx,202,t,16,0,'#526f84')
}
block(108,170,'单张图像','物体与前景掩码','源相机对齐')
block(342,210,'①  TGS','预测一组三维高斯','共享中心与形状')
block(619,256,'②  深度与可靠性','六台相机 · 3 行 2 列','不透明度与深度集中程度','#e2f5ef','#62ae9c')
block(939,295,'③  Zero123++ v1.1','Depth ControlNet','按位置调节，全程 36 步','#e2f5ef','#62ae9c')
block(1218,174,'六张彩色图','跨视图一致性','同机位保真度')
for(let [x,y] of [[193,237],[447,491],[747,791],[1087,1131]])line([[x,165],[y,165]])
line([[108,108],[108,63],[939,63],[939,108]])
mid(523,45,'彩色参考图保留外观信息',18,1,'#265672')
line([[619,222],[619,267]],'#176d60',false)
rect(415,267,409,72,'#e2f5ef','#62ae9c',1.3)
mid(619,296,'前景控制强度 = 0.50 + 0.50 R',19,1,'#176d60')
mid(619,323,'R 为两项百分位均值，背景强度为 0.75',16,0,'#176d60')
line([[824,303],[939,303],[939,222]],'#176d60',false)
text(960,285,'逐层调节控制残差',16,1,'#176d60')
text(27,324,'无需训练 · 不修改深度',17,1,'#226d67')
save('pipeline',1328,370)

function csv(f){let [h,...rows]=fs.readFileSync(f,'utf8').trim().split(/\r?\n/);return rows.map(r=>Object.fromEntries(h.split(',').map((k,j)=>[k,r.split(',')[j]])))}
const d=csv('summary.csv').concat(csv('rank_summary.csv')).filter(r=>r.group==='test')
text(30,44,'分数越高，深度就越可靠吗？',26,1)
text(30,79,'30 个物体，每个物体 6 个视角。各视角按分数等分为五组，纵轴是满足 5% 误差要求的预测前景占比。',17)
let keys=['confidence','opacity','rank'],colors=['#a04c2b','#14658b','#147866']
for(let m=0;m<3;m++){
 let x0=90+m*385,r=d.find(z=>z.method===keys[m]),c=colors[m]
 let y=t=>391-(t-40)*6
 mid(x0+130,132,['原综合置信度 C','不透明度 α','两项排名均值 R'][m],21,1,c)
 for(let j=40;j<=70;j+=10){text(x0-10,y(j)+5,j+'%',14,0,'#526f84','end');line([[x0,y(j)],[x0+275,y(j)]],'#d5e2ec',false,false,1)}
 let pts=[]
 for(let j=0;j<5;j++){
  let rate=r['good'+(j+1)]*100,x=x0+15+j*62;pts.push([x,y(rate)])
  mid(x,y(rate)-16,rate.toFixed(1),15,1,c);mid(x,415,['最低','2','3','4','最高'][j],15)
 }
 line(pts,c,false,false,3)
 for(let [x,z] of pts)b.push('<circle cx="'+x+'" cy="'+z+'" r="5" fill="'+c+'"/>')
 mid(x0+130,458,r.good_order+' / 30 个物体最高组优于最低组',17,1,c)
}
save('quintiles',1170,487)

const z=csv('generation/transfer.csv')
text(35,46,'深度排序的改善，能否传递到六视图？',26,1)
text(35,82,'每点代表一个物体，比较 R 与 P。越靠右，深度排序越准。越靠上，生成视图越一致。',17)
let xA=a=>112+(a+.05)*2375,yA=a=>108+(.09-a)*3380
rect(112,108,760,460,'white')
rect(xA(0),108,xA(.27)-xA(0),yA(0)-108,'#e6f5f2')
for(let j=-2;j<=4;j++){
 let y=yA(j*.02)
 line([[112,y],[872,y]],j?'#d8e3e9':'#486a83',false,false,j?1:1.7)
 text(98,y+6,(j*.02).toFixed(2),16,0,'#38556a','end')
}
for(let j=-1;j<=5;j++){
 let x=xA(j*.05)
 line([[x,108],[x,568]],j?'#d8e3e9':'#486a83',false,false,j?1:1.7)
 mid(x,594,(j*.05).toFixed(2),16,0,'#38556a')
}
mid(486,632,'深度排序改善量    AUROC(R) − AUROC(C)',18,1)
b.push('<g transform="translate(25 336) rotate(-90)">');mid(0,0,'一致性改善量    MEt3R(P) − MEt3R(R)',18,1);b.push('</g>')
for(let o of z){
 const a=+o.delta_auc,m=-o.delta_met3r,x=xA(a),y=yA(m),c=a>0&&m>0?'#087869':a>0?'#b34e2d':'#62778e'
 b.push('<circle cx="'+x+'" cy="'+y+'" r="7.3" fill="'+c+'" stroke="white" stroke-width="1.6"/>')
 if(['N24','X216','N04','X080','H05','X214','X206','X174'].includes(o.id))text(x+11,y+(o.id==='X080'?20:-8),o.id,15,1,c)
}
text(910,157,'26 个物体',21,1)
text(910,210,'其中 21 个深度排序提高',18,1)
text(910,285,'9 个',34,1,'#087869')
text(910,316,'MEt3R 同时改善',19)
text(910,406,'12 个',34,1,'#b34e2d')
text(910,437,'MEt3R 反而升高',19)
text(910,532,'另 5 个排序下降',18,0,'#62778e')
save('transfer',1150,660)

const dual=csv('generation/dual.csv')
const ids=dual.filter(x=>x.arm==='T').map(x=>x.id),keys2=[...new Set(dual.map(x=>x.arm))]
const pal=['#dfe6ed','#5b87b1','#d49442','#147767']
const names={T:'仅分时',P:'原分数分时',R:'排名分时',D:'直接调节'}
text(23,39,'哪些物体同时超过了无引导 A 和固定引导 F？',25,1)
text(23,73,'每个色块对应一个物体。每项指标都须严格低于 A 和 F，才能记为该项改善。全图指标仍需配合局部红框核查。',17)
for(let [i,t] of ['均未超过两基线','仅 MEt3R','仅 LPIPS','两项均超过两基线'].entries()){let x=[25,252,429,590][i];rect(x,97,18,18,pal[i]);text(x+28,112,t,16,1)}
for(let j=0;j<2;j++){
 const sel=j?ids.slice(14):ids.slice(0,14),y=166+j*256
 text(25,y,j?'补充组  ·  12 件':'诊断组  ·  14 件',18,1)
 for(let i=0;i<sel.length;i++)mid(216+61*i,y,sel[i],15,1)
 for(let k=0;k<keys2.length;k++){
    const a=keys2[k],y0=y+15+k*44;let n=0
    text(24,y0+25,a+'   '+names[a],17,1)
    for(let i=0;i<sel.length;i++){
        let u=dual.find(z=>z.id===sel[i]&&z.arm===a),v=+u.beat_met3r+2*u.beat_lpips
        rect(188+61*i,y0,56,38,pal[v])
        if(v===3){n++;mid(216+61*i,y0+26,'✓',20,1,'white')}
    }
    text(1050,y0+25,n+' / '+sel.length,18,1,'#147767')
 }
}
save('dual',1140,626)
