// Show the exact tensors used by the pilot for six views and the control weights.
const fs=require('fs'),cp=require('child_process')
const id='X106',d='../inspect61/runs/'+id+'-42/',keys=['A','J']
const blue='#143650',teal='#006f67',grey='#4a667c'
const W=2280,H=1515
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="white"/>'
function t(x,y,s,n=20,c=blue,b=0,anc='start'){svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" text-anchor="'+anc+'" font-weight="'+(b?700:400)+'" fill="'+c+'">'+s+'</text>'}
function rect(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function def(k,file){let raw=fs.readFileSync(file);svg+='<defs><image id="'+k+'" width="'+raw.readUInt32BE(16)+'" height="'+raw.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+raw.toString('base64')+'"/></defs>'}
function pic(k,v,x,y,n){
 rect(x,y,n,n,k==='D'?'#101e2b':'#808080')
 svg+='<svg x="'+x+'" y="'+y+'" width="'+n+'" height="'+n+'" viewBox="'+(v?[320*((v-1)%2),Math.floor((v-1)/2)*320,320,320].join(' '):'0 0 640 640')+'"><use xlink:href="#'+k+'"/></svg>'
}
function matrix(p){
 const b=fs.readFileSync(p),off=b[6]===1?10+b.readUInt16LE(8):12+b.readUInt32LE(8)
 if(b.length-off!==6*40*40*4)throw Error(p)
 return Array.from({length:9600},(_,i)=>b.readFloatLE(off+i*4))
}
def('src','../inspect61/data/'+id+'/input.png');def('D','../inspect61/data/'+id+'/raw.png')
for(const k of keys)def(k,d+k+'.png')
const m=matrix(d+'J-strength.npy')

const rust='#ab4715',navy='#225682'
function label(x,y,str,n,c=blue,wt=0){t(x,y,str,n,c,wt,'middle')}
function frame(x,y,w,h,bg,stroke){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="18" fill="'+bg+'" stroke="'+stroke+'" stroke-width="2.2"/>'}
function path(d,c){svg+='<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="4" stroke-linejoin="round"/>'}
function tri(x,y,c,deg=0){svg+='<path d="M0 0 l-20 -10 v20Z" transform="translate('+x+' '+y+') rotate('+deg+')" fill="'+c+'"/>'}
function grid(k,x,y,n,cols=3){
 for(let v=1;v<=6;v++){
  let l=x+((v-1)%cols)*(n+5),b=y+Math.floor((v-1)/cols)*(n+5)
  if(k!=='mask')pic(k,v,l,b,n)
  else{
   rect(l,b,n,n,'#ebeef0')
   for(let i=0;i<1600;i++){
    let f=1-m[(v-1)*1600+i]/.75
    if(f>0)rect(l+i%40*n/40,b+Math.floor(i/40)*n/40,n/40+.18,n/40+.18,'rgb('+[235-49*f,238-171*f,240-217*f].map(Math.round).join(',')+')')
   }
  }
  t(l+5,b+18,''+v,16,k==='mask'?grey:'#fff',1)
 }
}
rect(21,25,9,50,teal)
t(52,65,'早期探索   /   局部调节（已移出主线）',42,blue,1)
t(2256,61,'实际样例   /   球头立柱 X106   ·   种子 42',25,grey,0,'end')
frame(22,318,285,450,'#f9fbfd','#b8ccdb')
label(164,379,'输入原图',35,blue,1)
pic('src',0,47,413,235)
label(164,697,'单张彩色图',26)
label(164,734,'前景居中裁剪',23,grey)
for(let yy of [174,567])frame(390,yy,610,362,'#f1f7fb','#9abbd1')
t(419,228,'01    共享三维先验',32,navy,1)
t(419,305,'TGS',35,navy,1)
t(419,357,'单图预测 3DGS',26)
t(419,400,'同一组高斯',25)
t(419,441,'渲染六张深度',25)
grid('D',667,271,99)
t(419,621,'02    无引导预览',32,navy,1)
t(419,696,'Zero123++',32,navy,1)
t(419,748,'第一次采样',26)
t(419,791,'提取前景轮廓',25)
t(419,834,'保留可见间隙',25)
grid('A',667,663,99)
frame(1089,174,517,755,'#fff8ef','#d98c53')
t(1121,231,'03    局部深度权重',31,rust,1)
t(1121,292,'预览有空隙，深度却填满',28,blue,1)
t(1121,348,'将预览轮廓与深度轮廓对齐',25)
t(1121,391,'仅在疑似误填处减弱控制',25)
path('M1347 419 v42',rust);tri(1347,472,rust,90)
grid('mask',1133,496,139)
label(1347,838,'局部减弱量',29,rust,1)
label(1347,885,'橙色越深，深度控制越弱',25)
frame(1718,174,540,755,'#eff9f6','#64a89e')
label(1988,231,'04    自适应深度引导',33,teal,1)
label(1988,289,'Zero123++  +  Depth ControlNet',27,blue,1)
label(1988,338,'同一种子第二次采样',25)
label(1988,381,'逐层调节控制残差',25)
grid('J',1753,439,153)
label(1988,816,'六张 RGB 图像',31,teal,1)
label(1988,868,'V2、V5 的球头数从 6 / 7 变为 6 / 6',23)
path('M307 543 H346 V354 H378 M346 543 V748 H378',navy);tri(390,354,navy);tri(390,748,navy)
path('M1000 354 H1072 M1000 748 H1072',navy);tri(1089,354,navy);tri(1089,748,navy)
path('M1606 539 H1700',rust);tri(1718,539,rust)
label(1662,519,'权重',22,rust,1)
path('M818 174 V140 H1988 V160',teal);tri(1988,174,teal,90)
label(1403,125,'六视角深度条件',25,teal,1)
path('M165 768 V986 H1988 V945',navy);tri(1988,929,navy,-90)
label(1103,972,'原图提供相同的外观条件',25,navy,1)
const renderPath='fields/X106-42/J-field.png',done=fs.existsSync(renderPath)
path('M2162 929 V1040',teal);tri(2162,1053,teal,90)
frame(1718,1053,540,278,'#eff9f6','#64a89e')
label(1988,1122,'05    提取六视图前景',32,teal,1)
label(1988,1195,'U²-Net 分割物体',28)
label(1988,1252,'白底合成，缩放至 512 × 512',24,grey)
for(let x of [1718,1126]){path('M'+x+' 1196 h-70',teal);tri(x-83,1196,teal,180)}
frame(1126,1053,509,278,'#eff9f6','#64a89e')
label(1380,1122,'06    FreeSplatter-O',32,teal,1)
label(1380,1195,'六视图联合预测 3DGS',27)
label(1380,1252,'位置、尺度、旋转、颜色与不透明度',23,grey)
frame(22,1053,1021,278,'#f1f7fb','#9abbd1')
t(53,1131,'最终 3DGS',36,navy,1)
t(53,1191,'可保存为 PLY',27)
t(53,1247,'从新相机位置渲染',25,grey)
if(done){
 def('final',renderPath)
 for(let j=0;j<3;j++)svg+='<svg x="'+(322+j*231)+'" y="1080" width="222" height="222" viewBox="'+(j*320)+' 0 320 320"><use xlink:href="#final"/></svg>'
}else {
 label(685,1161,'同一组重建高斯  →  多个新视角',29,navy,1)
 label(685,1229,'下游验证设计，尚未计入六视图结果',25,grey)
}
rect(22,1380,2235,2,'#d4e0e7')
t(25,1448,'前端 TGS',27,navy,1);t(195,1448,'单图粗几何，提供六张深度图',25)
t(864,1448,'后端 FreeSplatter-O',27,teal,1);t(1189,1448,'用生成的六视图重建最终高斯',25)
t(2256,1448,'预训练权重冻结    /    无需网格提取',24,grey,0,'end')
fs.writeFileSync('paper/exploratory.svg',svg+'</svg>\n')
for(let [path,opt] of [['figures/exploratory.png',['-z','.69']],['paper/exploratory@2x.png',['-z','2']],['paper/exploratory.pdf',['-f','pdf']]])cp.execFileSync('rsvg-convert',['--unlimited',...opt,'-o',path,'paper/exploratory.svg'])
