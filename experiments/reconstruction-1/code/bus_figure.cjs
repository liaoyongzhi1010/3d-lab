// Compose a paper figure from intact RGB and reference tiles. All annotations live in the SVG layer.
const fs=require('node:fs'), cp=require('node:child_process'), path=require('node:path')
const src=process.argv[2]||'.'
const el=[], defs=[],ink='#172e41',muted='#456278',teal='#006a60',red='#d71f34'
function box(x,y,w,h,fill,stroke='none',sw=0){el.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')}
function text(x,y,t,n,c=ink,b=0,mid=false){el.push('<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, sans-serif" font-weight="'+(b?700:400)+'" font-size="'+n+'" fill="'+c+'">'+t+'</text>')}
function ref(id,file){
 const data=fs.readFileSync(path.join(src,file))
 defs.push('<image id="'+id+'" width="'+data.readUInt32BE(16)+'" height="'+data.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+data.toString('base64')+'"/>')
}
function tile(id,x,y,w,h,q){
 el.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" overflow="hidden" viewBox="'+q.join(' ')+'"><use xlink:href="#'+id+'"/></svg>')
}
function write(file,w,h){
 const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'"><defs>'+defs.join('')+'</defs>'+el.join('')+'</svg>'
 cp.execFileSync('rsvg-convert',['-o',path.join(src,file+'.png')],{input:svg,env:{...process.env,XDG_CACHE_HOME:process.env.TMPDIR||'/tmp'}})
 el.length=0;defs.length=0
}
ref('source','bus-input.png');ref('depth','bus-42-weak-depth.png')
ref('a','bus-42-A.png');ref('w','bus-42-weak.png');ref('gt','bus-GT.png')
box(0,0,1620,1078,'#f5f7fa')
text(28,50,'同一辆校车，同一侧的车窗有几格？',39,ink,1)
text(1134,45,'Zero123++ v1.1    /    seed 42',24,muted)
text(28,95,'车头都朝右。看车尾到侧门之间的灰紫色窗格，门上的小窗不计入。红框内的窗格按从左到右编号。',25,muted)
box(25,119,1570,2,'#bfd0d7')
;['输入图','V3   俯视  +30°','V3   红框放大','V4   仰视  −20°','V4   红框放大'].forEach((t,i)=>text([124,390,734,1070,1414][i],162,t,24,ink,1,true))
tile('source',22,188,199,116,[85,182,465,271])
text(122,337,'原图是另一侧',18,muted,0,true)
text(123,487,'V4 预测深度',20,muted,1,true)
tile('depth',27,498,192,115,[350,410,256,153])
const rows=[
 ['a','无引导','3 格 / 4 格',[[90,112,133],[79,89,99,112]]],
 ['w','预测深度','3 格 / 3 格',[[89,112,134],[76,93,110]]],
 ['gt','扫描真值','6 格 / 6 格',[[92,114,134,154,173,190],[79,93,107,123,139,157]]]
]
for(let r=0;r<3;r++){
 const y=183+257*r,[id,name,counts,dots]=rows[r],color=[red,teal,ink][r]
 const ty=y+(r===2?89:195)
 box(21,ty-25,5,65,color)
 text(39,ty,name,27,color,1);text(40,ty+33,counts,23,color,1)
 if(r===2)text(40,ty+78,'车门靠近车头',20,muted)
 for(let j=0;j<2;j++){
   const x=j?915:235, X=j*320, Y=320, baseX=j?31:24,baseY=80
   const zx=j?1236:556, scale=310/260
   const bounds=r===2?(j?[68,114,99,41]:[81,134,119,56]):(j?[63,127,55,37]:[76,151,69,43])
   const [u,v,a,b]=bounds
   tile(id,x,y,310,217,[X+baseX,Y+baseY,260,182])
   for(const [c,sw] of [['#fff',5],[red,3]])box(x+(u-baseX)*scale,y+(v-baseY)*scale,a*scale,b*scale,'none',c,sw)
   const zoom=r===2?(j?[58,101,124,62]:[74,131,130,65]):(j?[54,121,76,38]:[67,146,92,46])
   const [l,t,w,h]=zoom
   box(zx,y,355,225,'white')
   tile(id,zx,y,355,177.5,[X+l,Y+t,w,h])
   box(zx,y,355,177.5,'none',red,2)
   dots[j].forEach((q,n)=>{
     let px=zx+355*(q-l)/w
     box(px-1.3,y+181,2.6,10,muted)
     text(px,y+216,String(n+1),22,color,1,true)
   })
 }
 box(25,y+238,1570,1,'#bdcdd5')
}
text(26,987,'无引导的 V4 多出一道窄分隔。加深度后，两张图都画成 3 格，但仍然把真值中靠前的车门画到了中间。',25,ink,1)
text(27,1037,'GSO  /  SCHOOL_BUS     ·     同图、同种子、36 步     ·     Splatter Image 预测深度，ControlNet 强度 0.25     ·     原始像素裁切放大，标号为人工判读',20,muted)
write('windows',1620,1078)

for (const method of ['A','weak','GT']){
 const b=fs.readFileSync(path.join(src,'bus-42-'+method+'-mesh.jpg'))
 defs.push('<image id="mesh'+method+'" width="360" height="720" xlink:href="data:image/jpeg;base64,'+b.toString('base64')+'"/>')
}
ref('source','bus-input.png');ref('depth','bus-42-weak-depth.png')
ref('A','bus-42-A.png');ref('weak','bus-42-weak.png');ref('GT','bus-GT.png')
box(0,0,1892,1130,'#f4f6f8')
text(26,46,'校车   /   全部六视图与网格',37,ink,1)
text(760,44,'同一输入   ·   Zero123++ v1.1   ·   seed 42   ·   每视角 320 × 320   ·   FreeSplatter',24,muted)
for(let j=0;j<7;j++)text(294+j*244,99,j===6?'网格':'V'+(j+1),25, j===2||j===3?red:ink,1,true)
;['A','weak','GT'].forEach((id,i)=>{
 const y=117+245*i
 text(18,y+105,['无引导','预测深度','扫描真值'][i],26,ink,1)
 text(18,y+142,['基线','强度 0.25','仅评估'][i],21,muted)
 for(let j=0;j<6;j++){
   tile(id,175+244*j,y,238,238,[(j%2)*320,Math.floor(j/2)*320,320,320])
 }
 tile('mesh'+id,175+244*6,y,238,238,[0,360,360,360])
})
box(662,116,485,731,'none',red,3)
text(91,892,'原图',24,ink,1,true)
tile('source',17,910,156,156,[0,0,635,635])
for(let j=0;j<6;j++){
 text(294+244*j,892,'V'+(j+1)+' 深度',22,ink,1,true)
 tile('depth',192+244*j,899,204,204,[(j%2)*320,Math.floor(j/2)*320,320,320])
}
text(1663,951,'网格 F-score',22,ink,1)
text(1663,992,'无引导   0.742',21,ink)
text(1663,1031,'加深度   0.872',21,teal)
text(1663,1070,'仅此种子',19,muted)
write('bus-full',1892,1130)

ref('baseline','windows-A.png');ref('weak','windows-weak.png')
box(0,0,1570,1108,'#f5f7fa')
text(25,45,'校车复测   /   只比较同侧门后的窗格',34,ink,1)
text(26,86,'每个种子横向比较 V3 和 V4。左半无引导，右半为预测深度 0.25。下方 6 组都未清楚复现第 42 号种子的额外分隔。',22,muted)
;['无引导   V3','无引导   V4','深度引导   V3','深度引导   V4'].forEach((t,j)=>text(277+365*j,137,t,23,j>1?teal:ink,1,true))
for(let i=0;i<6;i++){
 const y=156+i*151
 text(20,y+80,'#'+i,25,ink,1)
 for(let j=0;j<4;j++){
  const x=99+j*365
  tile(j>1?'weak':'baseline',x,y,356,144,[i%3*258+(j%2?23:15),Math.floor(i/3)*280+(j%2?147:31),218,88])
 }
}
text(26,1091,'Google Scanned Objects   /   SCHOOL_BUS     ·     Zero123++ v1.1     ·     配对种子 0–5     ·     局部裁切，未重新训练',19,muted)
write('repeats',1570,1108)
