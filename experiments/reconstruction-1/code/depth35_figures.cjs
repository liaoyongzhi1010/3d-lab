const fs=require('fs'),cp=require('child_process'),path=require('path')
const root=process.argv[2]||'experiment-preview/depth35/raw',out=process.argv[3]||'experiments/reconstruction-1/results/depth35/figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=143, W=left+N*cols.length+18,H=126+N*rows.length+17;
 let buf=[],ds=new Map()
 const rect=(x,y,w,h,b,stroke='none',s=0)=>buf.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+b+'" stroke="'+stroke+'" stroke-width="'+s+'"/>')
 const t=(x,y,msg,sz=19,bold=0,col='#18304b',anchor='start')=>buf.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+sz+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+msg+'</text>')
 const pic=(file,x,y,v=-1,box)=>{
 const key=path.join(root,file.replace(/\/gt$/, '/GTdepth')+'.png')
 if(!ds.has(key))ds.set(key,{id:'im'+ds.size,raw:fs.readFileSync(key).toString('base64'),w:v<0?640:640,h:v<0?640:960})
 const id=ds.get(key).id
 let dim=v<0?640:320,ox=v<0?0:(v%2)*320,oy=v<0?0:Math.floor(v/2)*320
 rect(x,y,N-4,N-4,v<0?'#808080':'#192d40')
 buf.push('<svg x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" viewBox="'+[ox,oy,dim,dim].join(' ')+'"><use xlink:href="#'+id+'"/></svg>')
 if(box){const [a,b,c,d]=box.map(i=>i*(N-4)/320);rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,'#f6f8fb');t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')
 cols.forEach((c,j)=>t(left+N*(j+.5),105,c,18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=122+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'})
}

function sixrow(c,key,a,b){return [a,b,[[c+'/input',-1],...Array.from({length:6},(_,v)=>[c+'/'+key,v])]]}
const cols=['单图输入','V1  30°','V2  90°','V3  150°','V4  210°','V5  270°','V6  330°']
draw('six-original','Zero123++ v1.1  /  完整六视角深度条件','相机方位角从 30° 到 330°，仰角依次为 +30°、−20° 交替。这里将原始两列三行按顺序展开。',cols,['T10','W116','W118'].flatMap(c=>[sixrow(c,'raw','SI 预测',c),sixrow(c,'gt','GT 深度',c)]),155)

draw('sharp-first','三脚凳和四柱椅背  /  3DGS 六视角深度','同一行来自一组高斯的六次渲染。SI 已做相机校准，DA 为 Depth Anything V2 仅在输入机位提供的约束。',cols,['T10','W116'].flatMap(c=>[['si','SI 校准'],['sida','SI + DA'],['sharp','SHARP'],['gt','GT']].map(([f,n])=>sixrow(c,f,n,c))),152)
draw('tgs-first','TriplaneGaussian   /   凳腿与椅背的六机位对照','每列为同一个观察方向。深度由近到远从黑变白，蓝灰色为投影轮廓外。所有方法只看同一张输入。',cols,['T10','W116','W118'].flatMap(c=>[['si','SI 校准'],['tgs','TGS'],['gt','GT']].map(([f,n])=>sixrow(c,f,n,c))),147)

draw('tre-first','物体级单图模型  /  三维高斯渲染的六视角深度','每三行一个物体。蓝灰色为背景，前景逐视角归一化。TRELLIS 只用输入轮廓和颜色估计朝向与尺度。',cols,['T10','W116','W118'].flatMap(c=>[['tgs','TGS'],['tre','TRELLIS'],['gt','GT']].map(([f,n])=>sixrow(c,f,n,c))),153)

const cases={"T10":"三脚凳","T11":"五脚凳","T12":"四脚凳","W116":"四柱椅背","W117":"五柱椅背","W118":"六柱椅背","W101":"七柱椅背","W98":"球头立柱"}
const methods=[['raw','SI 原始','旧半径 1.8'],['si','SI 校准','单图投影校准'],['sida','SI + DA','可见面融合'],['sharp','SHARP','前景提取后'],['tgs','TGS','TriplaneGaussian'],['tgsda','TGS + DA','可见面融合'],['tre','TRELLIS','已配准'],['treda','TRELLIS + DA','已配准并融合'],['gt','GT 深度','仅评测']]
for(const [c,label] of Object.entries(cases)){
 draw(c,label+'  /  '+c+'   ·   单图高斯预测的六张深度与真实参考','逐视角独立编码，近黑远白，蓝灰背景。DA 只预测输入机位的相对深度。按 V1 到 V6 展开，每行一组完整条件。',cols,methods.map(([f,a,b])=>sixrow(c,f,a,b)),190)
 draw(c+'-fixed',label+'  /  '+c+'   ·   统一深度范围对照','相同颜色代表相同相机轴向深度，近 1.4（黄） → 1.8（青） → 2.2（蓝） → 远 2.6（紫）。仅用于观察。',cols,methods.slice(1).map(([f,a,b])=>sixrow(c,f+'-fixed',a,b)),180)
}
const best=[['si','SI 校准'],['tgs','TGS'],['tre','TRELLIS'],['gt','GT 深度']]
draw('compare','单图生成的三维高斯   /   六个机位逐列对齐','相机轴向深度统一映射。黄色近，蓝紫色远，深色为背景。每组最后一行均为真实深度。仅用于观察。',cols,['T10','W118'].flatMap(c=>best.map(([k,a])=>sixrow(c,k+'-fixed',a,c==='T10'?'三脚凳':'六柱椅背'))),153)
draw('fusion','单目融合消融   /   同一组三维高斯沿源视线校正后重渲染','四柱椅背 W116    ·    DA 为单张输入上的 Depth Anything V2，六视图对应同一组融合后的高斯。黄色近，蓝紫色远。',cols,methods.filter(([f])=>!['raw','sharp'].includes(f)).map(([f,a,b])=>sixrow('W116',f+'-fixed',a,b)),159)
function packed(c){
 const grid=best, gap=12,N=276,W=gap+grid.length*(N+gap),H=153+N*1.5
 let svg='<svg width="'+W+'" height="'+H+'" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="#f4f7fa"/>'
 const text=(x,y,str,n)=>svg+='<text fill="#142f46" font-size="'+n+'" x="'+x+'" y="'+y+'">'+str+'</text>'
 text(15,33,'ControlNet 条件图   /   '+cases[c]+'  ·  '+c,24)
 text(15,64,'每一栏均有 6 张深度，原始尺寸 640 × 960。第一行 V1、V2，第二行 V3、V4，第三行 V5、V6。GT 仅用于对照。',17)
 grid.forEach(([k,a],i)=>{
    const x=gap+(N+gap)*i
    text(x+4,103,a,20)
    svg+='<rect x="'+x+'" y="116" width="'+N+'" height="'+N*1.5+'" fill="#15283d"/><image x="'+x+'" y="116" width="'+N+'" height="'+N*1.5+'" xlink:href="data:image/png;base64,'+fs.readFileSync(path.join(root,c,k==='gt'?'GTdepth.png':k+'.png')).toString('base64')+'"/>'
 })
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,c+'-pack.png')],{input:svg+'</svg>'})
}
Object.keys(cases).forEach(packed)

const rgbMethods=[['A42','无引导'],['si-rgb','SI 校准'],['tgs-rgb','TGS'],['tre-rgb','TRELLIS'],['GT','GT 彩色']]
for(const [c,label] of Object.entries(cases)){
 if(!fs.existsSync(path.join(root,c,'tre-rgb.png')))continue
 draw(c+'-rgb',label+'  /  '+c+'   ·   同一输入和种子下的彩色六视图','Zero123++ v1.1  ·  种子 42，36 步，深度引导固定为 0.5。GT 只用于评价。',cols,rgbMethods.map(([f,a])=>sixrow(c,f,a,bLabel(f))),174)
}
function bLabel(f){return f==='GT'?'参考':f==='A42'?'无深度':'六视角深度'}

function focus(c,lbl,views,boxes){
 const table=[['A42','无引导'],['tgs','TGS 深度'],['tgs-rgb','TGS 引导'],['gt','GT 深度'],['GT','GT 彩色']]
 draw(c+'-detail',lbl+'  /  '+c+'   ·   同一位置的深度与生成结果','红框为同一机位的固定区域。灰度是引导深度，GT 只用于对照。', ['输入',...views.map(i=>'V'+i)],table.map(([k,a])=>[a,'',[[c+'/input',-1],...views.map((i,j)=>[c+'/'+k,i-1,boxes[j]])]]),222)
}
focus('T10','三脚凳的多余支撑',[2,4,6],[[152,107,112,140],[110,96,95,148],[64,113,70,134]])
focus('W116','四柱椅背的立柱间距',[1,4,5],[[55,61,200,125],[103,57,158,124],[58,67,214,128]])
