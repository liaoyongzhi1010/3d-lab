// Show the exact tensors used by the pilot for six views and the control weights.
const fs=require('fs'),cp=require('child_process')
const id='X215',d='../inspect61/runs/'+id+'-123/',keys=['F']
const blue='#143650',teal='#006f67',grey='#4a667c'
const W=2230,H=1110
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="white"/>'
function t(x,y,s,n=20,c=blue,b=0,anc='start'){svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" text-anchor="'+anc+'" font-weight="'+(b?700:400)+'" fill="'+c+'">'+s+'</text>'}
function rect(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function def(k,file){let raw=fs.readFileSync(file);svg+='<defs><image id="'+k+'" width="'+raw.readUInt32BE(16)+'" height="'+raw.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+raw.toString('base64')+'"/></defs>'}
function pic(k,v,x,y,n){
 rect(x,y,n,n,k==='D'?'#101e2b':'#808080')
 svg+='<svg x="'+x+'" y="'+y+'" width="'+n+'" height="'+n+'" viewBox="'+(v?[320*((v-1)%2),Math.floor((v-1)/2)*320,320,320].join(' '):'0 0 640 640')+'"><use xlink:href="#'+k+'"/></svg>'
}
def('src','../inspect61/data/'+id+'/input.png');def('D','../inspect61/data/'+id+'/raw.png')
for(const k of keys)def(k,d+k+'.png')


const rust='#ab4715',navy='#225682'
function label(x,y,str,n,c=blue,wt=0){t(x,y,str,n,c,wt,'middle')}
function frame(x,y,w,h,bg,stroke){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="18" fill="'+bg+'" stroke="'+stroke+'" stroke-width="2.2"/>'}
function path(d,c){svg+='<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="4" stroke-linejoin="round"/>'}
function tri(x,y,c,deg=0){svg+='<path d="M0 0 l-20 -10 v20Z" transform="translate('+x+' '+y+') rotate('+deg+')" fill="'+c+'"/>'}
function grid(k,x,y,n,cols=3){
 for(let v=1;v<=6;v++){
  let l=x+((v-1)%cols)*(n+5),b=y+Math.floor((v-1)/cols)*(n+5)
  pic(k,v,l,b,n)
  t(l+7,b+20,'V'+v,17,'#fff',1)
 }
}
rect(20,21,10,52,teal)
t(56,65,'单图到三维高斯重建',43,blue,1)
t(2204,60,'玩具马   /   种子 123   /   预训练模型冻结',26,grey,0,'end')
frame(18,217,313,508,'#f8fbfd','#abc5d6')
label(174,283,'单张输入图',34,blue,1)
pic('src',0,42,325,264)
label(174,658,'前景居中裁剪',27,grey)
frame(409,132,535,566,'#f1f7fb','#99bad4')
label(677,191,'01   单图几何先验',32,navy,1)
label(677,250,'TGS 预测粗 3DGS',29,blue)
grid('D',443,289,152)
label(677,653,'同一组三维高斯渲染六张深度图',24,navy)
path('M331 412 H390',navy);tri(409,412,navy)
frame(1021,132,554,566,'#eff9f6','#6ead9f')
label(1298,191,'02   深度引导六视图生成',32,teal,1)
label(1298,250,'Zero123++  +  Depth ControlNet',27,blue,1)
grid('F',1065,289,152)
label(1298,651,'联合去噪 36 步，深度强度 0.75',24,teal)
path('M944 412 H1003',teal);tri(1021,412,teal)
path('M174 725 V799 H1298 V717',navy);tri(1298,698,navy,-90)
label(734,781,'原始彩色参考图提供外观与纹理',27,navy,1)
frame(1654,132,556,678,'#fff8ef','#d99c6b')
label(1932,191,'03   六视图重建',32,rust,1)
label(1932,254,'前景分割与白底合成',27)
path('M1932 278 v32',rust);tri(1932,323,rust,90)
label(1932,376,'FreeSplatter-O',34,rust,1)
label(1932,426,'预测位置、尺度、旋转、颜色与不透明度',23)
path('M1575 412 H1637',rust);tri(1654,412,rust)
const renderPath='fields/X215-123/F-field.png'
if(fs.existsSync(renderPath)){
 def('final',renderPath)
 for(let j=0;j<2;j++)svg+='<svg x="'+(1680+j*257)+'" y="465" width="244" height="244" viewBox="'+(j*320)+' 0 320 320"><use xlink:href="#final"/></svg>'
 label(1932,770,'最终 3DGS 的两个新视角',26,rust,1)
}else{
 label(1932,581,'最终 3DGS',37,rust,1);label(1932,645,'导出 PLY 并渲染新视角',27)
}
rect(20,867,2186,2,'#d1dee6')
t(32,938,'前端 3DGS',29,navy,1);t(258,938,'提供六个相机视角共享的几何条件。',26)
t(32,1011,'后端 3DGS',29,rust,1);t(258,1011,'根据生成的六张彩色图重建，可独立渲染。',26)
t(2200,941,'单次扩散采样',30,teal,1,'end')
t(2200,1009,'生成阶段无需真值或物体类别标签',26,grey,0,'end')
fs.writeFileSync('paper/main-flow.svg',svg+'</svg>\n')
for(let [path,opt] of [['figures/main-flow.png',['-z','.7']],['paper/main-flow@2x.png',['-z','2']],['paper/main-flow.pdf',['-f','pdf']]])cp.execFileSync('rsvg-convert',['--unlimited',...opt,'-o',path,'paper/main-flow.svg'])

for(const p of ['figures/main-flow.png','paper/main-flow.svg','paper/main-flow@2x.png','paper/main-flow.pdf'])fs.copyFileSync(p,p.replace('main-flow','pipeline'))
