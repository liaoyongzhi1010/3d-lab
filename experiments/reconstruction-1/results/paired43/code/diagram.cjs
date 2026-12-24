// Standalone publication diagram using measured data, generated from the archive.
const fs=require('fs'),cp=require('child_process'),path=require('path')
const src=process.argv[2], npz=process.argv[3], which=process.argv[4]||'C', dest=process.argv[5]||'figures/pipeline'
const tuned=which==='G',item=path.basename(src)
const ink='#102d47',teal='#007c72',sky='#2358ab',amber='#aa501c',gray='#4b6579'
let b=[]
const add=s=>b.push(s)
const rect=(x,y,w,h,r=15,fill='white',stroke='#c7d6e0',sw=2)=>add('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" stroke="'+stroke+'" stroke-width="'+sw+'" fill="'+fill+'"/>')
const text=(x,y,t,sz=22,c=ink,bold=0,start=0)=>add('<text x="'+x+'" y="'+y+'" font-weight="'+(bold?700:400)+'" font-size="'+sz+'" fill="'+c+'" text-anchor="'+(start?'start':'middle')+'">'+t+'</text>')
const line=(s,c=teal,arrow=true,w=3)=>add('<path d="'+s+'" stroke="'+c+'" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="'+w+'" '+(arrow?'marker-end="url(#a'+c.slice(1)+')"':'')+'/>')
const pic=(f,x,y,w,h)=>add('<image x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" xlink:href="data:image/png;base64,'+fs.readFileSync(path.join(src,f+'.png')).toString('base64')+'"/>')
function arr(k){const b=cp.execFileSync('unzip',['-p',npz,k+'.npy']);let s=b.readUInt16LE(8)+10;return new Float32Array(b.buffer.slice(b.byteOffset+s,b.byteOffset+b.length))}
function cloud(cx,cy){
 const pos=arr('xyz'),op=arr('opacity'),points=[]
 for(let i=0;i<op.length;i++){
   const [x,y,z]=pos.subarray(i*3,i*3+3)
   if(op[i]>.10)points.push([y*.93-x*.37,-z*.97+.24*(.93*x+.37*y),.93*x+.37*y+.24*z,op[i]])
 }
 const range=[0,1].map(q=>{let p=points.map(v=>v[q]).sort((a,b)=>a-b);return [p[Math.floor(p.length*.002)],p[Math.floor(p.length*.998)]]})
 const scale=Math.min(...range.map(p=>165/(p[1]-p[0]))),center=range.map(p=>(p[0]+p[1])/2)
 points.sort((a,b)=>a[2]-b[2])
 add('<g clip-path="url(#field)">')
 for(const [u,v,z,o] of points){let s=Math.round(Math.max(0,Math.min(100,47+z*92)));add('<circle cx="'+(cx+(u-center[0])*scale).toFixed(1)+'" cy="'+(cy+(v-center[1])*scale).toFixed(1)+'" r="1.28" fill="rgb('+(4+s)+','+(72+s)+','+(88+s)+')" opacity="'+o.toFixed(2)+'"/>')}
 add('</g>')
}
add('<svg width="1940" height="1170" viewBox="0 0 1940 1170" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, PingFang SC, sans-serif"><defs><clipPath id="field"><rect x="345" y="255" width="282" height="190"/></clipPath>')
for(const color of [teal,sky,amber])add('<marker id="a'+color.slice(1)+'" markerWidth="12" markerHeight="12" refX="8" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path fill="'+color+'" d="M0 0 L9 4 L0 8z"/></marker>')
add('</defs>')
rect(0,0,1940,1170,0,'#f5f8fb','none')
text(46,67,'基于共享三维高斯的六视图一致性引导',44,ink,1,1)
text(48,113,'单张图像提供外观与几何信息，六个视角在同一次扩散采样中联合生成。',24,gray,0,1)
rect(1472,35,426,71,16,'#e2f3ef','none')
text(1685,80,tuned?'实验版 G   /   置信度增强与局部交换':'完整方法 C   /   自适应引导与高斯交换',22,teal,1)
const title=(x,w,t)=>text(x+w/2,214,t,26,ink,1)
line('M280 353H333');line('M633 353H686');line('M975 353H1028');line('M1458 353H1511')
for(const [x,w,t] of [[40,240,'单张输入'],[333,300,'TGS 预测三维高斯'],[686,289,tuned?'保留原始几何':'源视角轮廓校正'],[1028,430,'六相机渲染'],[1511,388,'Depth ControlNet']]){
 rect(x,164,w,374);title(x,w,t)
}
rect(61,249,198,201,10,'#e7eef2','none');pic('input',60,247,200,200);text(160,485,'物体图像',22,ink,1);text(160,516,'已分离前景',20,gray)
cloud(483,349)
text(483,244,'灰度图 ＋ 前景轮廓',19,gray)
text(483,485,'16,384 个高斯',22,teal,1);text(483,516,'位置、尺度、旋转、不透明度',18,gray)
for(const [j,t] of (tuned?['固定原始高斯场','按可见性计算支持度','保留原始深度条件']:['投影到输入相机','拟合位置与不透明度','小幅混合校正结果']).entries()){
 rect(706,244+78*j,249,53,9,'#e7f5f2','none');text(830,278+78*j,t,20,teal,1)
 if(j<2)line('M830 '+(299+j*78)+'v20')
}
text(830,488,tuned?'不做轮廓变形':'仅用输入轮廓拟合',20,gray);text(830,518,tuned?'固定强度作为下限':'60 步，网络权重冻结',19,gray)
pic(tuned?'raw':'opt',1068,239,158,237);pic(tuned?'raw-conf':'opt-conf',1260,239,158,237)
text(1147,511,'六视角深度',21,teal,1);text(1339,511,'置信度',21,teal,1)
text(1705,257,'深度条件按相机顺序拼接',22,ink)
for(let i=0;i<6;i++){let x=1589+i%2*122,y=280+Math.floor(i/2)*45;rect(x,y,109,38,7,'#e7f5f2','none');text(x+55,y+26,'V'+(i+1),20,teal,1)}
text(1705,460,tuned?'0.50 基础强度 ＋ 可信区域增强':'按置信度和时间步调节残差',21,teal,1)
text(1705,503,tuned?'前期增强，后期回到固定强度':'前期强化结构，后期减弱引导',20,gray)
line('M160 538 V663',sky);text(188,609,'彩色图像',19,sky,1,1)
line('M830 538 V663',amber);text(853,609,'高斯编号与可见权重',20,amber,1,1)
line('M1705 538 V596 H1259 V663');text(1479,580,'逐层注入深度残差',20,teal,1)
for(const [x,w,t,c,bg] of [[40,390,'参考图像条件',sky,'#edf4ff'],[485,464,'跨视图高斯交换',amber,'#fff6ed'],[1064,390,'Zero123++ v1.1',teal,'#e9f6f3'],[1511,388,'联合生成六张 RGB',ink,'white']]){
 rect(x,663,w,326,16,bg,'#c6d5df');text(x+w/2,710,t,27,c,1)
}
text(235,765,'前景居中裁剪',23,ink,1)
line('M235 784 V811',sky)
text(235,847,'图像编码器 ＋ VAE',23,ink,1)
text(235,906,'提供物体外观、纹理与身份',21,gray)
text(235,950,'与三维分支共用同一张输入',20,gray)
text(717,760,'①  按投影贡献汇聚六视图特征',22,ink)
text(717,808,tuned?'②  优先融合方向相近且特征相似的视角':'②  排除自身，聚合其他可见视角',21,ink)
text(717,856,'③  限制修正幅度并回投到各视图',22,ink)
rect(514,897,406,60,10,'#fce7d5','none')
text(717,935,'只在第 3–27 步交换（从 0 计）',21,amber,1)
line('M1064 794 H949',amber);text(1006,778,'当前估计',18,amber,1)
line('M949 891 H1064',amber);text(1006,876,'修正量',18,amber,1)
text(1259,761,'联合去噪  ·  36 步',24,ink,1)
rect(1106,797,305,67,12,'#fff','#aed4ce')
text(1259,838,'六格潜变量  3 行 × 2 列',22,teal,1)
text(1259,914,'每格 40 × 40 × 4',22,gray)
text(1259,951,'Euler ancestral 调度器',21,gray)
line('M1454 823H1511');pic(which,1620,722,170,255)
line('M235 989 V1051 H1259 V989',sky);text(750,1031,'参考图像特征贯穿去噪过程',21,sky,1)
text(1705,1036,'V1–V6   /   每张 320 × 320',21,gray)
line('M43 1090 H1896',teal,false,1)
text(46,1138,'几何条件',22,teal,1,1);text(210,1138,'外观条件',22,sky,1,1);text(374,1138,'三维特征交换',22,amber,1,1)
text(1195,1138,item+' 实测示例   ·   真值只用于评价   ·   不训练网络，不筛选候选组，不生成网格',22,gray)
add('</svg>')
fs.writeFileSync(dest+'.svg',b.join(''))
for(const fmt of ['png','pdf'])cp.execFileSync('rsvg-convert',['--unlimited','-f',fmt,'-o',dest+'.'+fmt,dest+'.svg'])
