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
 for(const [u,v,z,o] of points){let s=Math.round(Math.max(0,Math.min(100,47+z*92)));add('<circle cx="'+(cx+(u-center[0])*scale).toFixed(1)+'" cy="'+(cy+(v-center[1])*scale).toFixed(1)+'" r="1.28" fill="rgb('+(4+s)+','+(72+s)+','+(88+s)+')" opacity="'+(Math.round(o*4)/4).toFixed(2)+'"/>')}
 add('</g>')
}
add('<svg width="1810" height="660" viewBox="0 0 1810 660" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, PingFang SC, sans-serif"><defs><clipPath id="field"><rect x="362" y="219" width="248" height="195"/></clipPath>')
for(const color of [teal,sky])add('<marker id="a'+color.slice(1)+'" markerWidth="15" markerHeight="15" refX="12" refY="6" orient="auto" markerUnits="userSpaceOnUse"><path fill="'+color+'" d="M0 0 L13 6 L0 12z"/></marker>')
add('</defs>')
rect(0,0,1810,660,0,'white','none')
text(41,63,'单图三维先验引导的六视图生成',42,ink,1,1)
text(41,110,'在同一份三维高斯上渲染不同方向的深度，给六个视角提供共同的几何约束。',25,gray,0,1)
text(1558,67,'●  几何条件',22,teal,1);text(1700,67,'●  外观条件',22,sky,1)
const L=[[40,232,'输入图像'],[338,296,'TGS'],[700,305,'六视角深度'],[1070,351,'Zero123++ v1.1'],[1487,282,'六视角彩色图像']]
L.forEach(([x,w,l],i)=>{
 rect(x,161,w,344,18,i===3?'#eaf6f4':'#f7fafb',i===3?'#71b5ab':'#cedbe2')
 text(x+w/2,207,l,27,ink,1)
 if(i<4)line('M'+(x+w)+' 328 H'+(L[i+1][0]-4),teal,true,3.6)
})
rect(56,232,200,195,10,'#e7eef2','none')
pic('input',56,232,198,195)
text(156,470,'前景已分离',21,gray)
cloud(485,324)
text(486,444,'单图预测三维高斯',22,teal,1);text(486,481,'共享形状与可见性',20,gray)
rect(772,223,162,243,4,'#1a2733','none')
pic('raw',772,223,162,243);text(853,492,'按相机顺序拼接',20,gray)
rect(1092,245,307,70,12,'white','#a7d1c9')
text(1245,289,'Depth ControlNet',26,teal,1)
line('M1245 315 V355')
rect(1092,358,307,70,12,'#fff','#a7d1c9')
text(1245,402,'多视图联合去噪',25,ink,1)
text(1245,472,'预训练权重冻结',21,gray)
pic(which,1548,223,162,243);text(1628,492,'同一轮采样输出',20,gray)
line('M156 505 V573 H1245 V509',sky,true,3.6)
rect(459,545,513,55,16,'#fff','none')
text(716,581,'参考图像提供外观、颜色与纹理',25,sky,1)
text(1628,579,item+'  /  固定引导示例',20,gray)
add('</svg>')
fs.writeFileSync(dest+'.svg',b.join(''))
for(const fmt of ['png','pdf'])cp.execFileSync('rsvg-convert',['--unlimited','-f',fmt,'-o',dest+'.'+fmt,dest+'.svg'])
