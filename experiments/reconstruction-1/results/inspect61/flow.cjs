// Diagram of the actual sampling schedule. Only geometry and prompts are shared between passes.
const fs=require('fs'),cp=require('child_process')
let s='<svg xmlns="http://www.w3.org/2000/svg" width="1580" height="504" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="white"/>'
const steel='#275478',green='#006855',rust='#a84923'
function text(x,y,label,n,c){s+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" text-anchor="middle" fill="'+c+'">'+label+'</text>'}
function box(x,y,w,c,b,t,a,d){
 s+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="144" rx="11" fill="'+b+'" stroke="'+c+'" stroke-width="2"/>'
 text(x+w/2,y+45,t,28,c);text(x+w/2,y+86,a,23,'#173246');text(x+w/2,y+119,d,21,'#365065')
}
function arrow(d,tri,c=steel){s+='<path d="'+d+'" stroke="'+c+'" stroke-width="3" fill="none"/><path d="'+tri+'" fill="'+c+'"/>'}
const right=(x,y,w,c=steel)=>arrow('M'+x+' '+y+' h'+(w-14),'M'+(x+w)+' '+y+' l-17 -8 v16Z',c)
box(12,150,204,steel,'#f1f6fb','单张输入','居中前景','彩色图与掩码')
box(279,47,310,steel,'#f1f6fb','TGS 三维先验','预测一组三维高斯','渲染六个机位深度')
box(279,250,310,steel,'#f1f6fb','无引导预览','Zero123++ 联合采样','六视图提取前景')
box(669,150,351,rust,'#fff6ed','空隙跨视图复核','定位深度误填候选','投影到其余五个机位')
box(1108,150,450,green,'#eafaF6','局部深度引导','重用种子及彩色参考图','调节 13 路残差，生成六视图')
arrow('M216 222 H246 V119 H265','M279 119 l-17 -8 v16Z')
arrow('M246 222 V322 H265','M279 322 l-17 -8 v16Z')
arrow('M589 119 H625 V193 H657','M669 193 l-17 -8 v16Z')
arrow('M589 322 H625 V253 H657','M669 253 l-17 -8 v16Z')
right(1020,222,88,rust)
text(1064,202,'权重',20,rust)
arrow('M589 83 H1333 V136','M1333 150 l-8 -17 h16Z',green)
text(941,64,'六张深度图送入预训练 Depth ControlNet',23,green)
arrow('M114 294 V447 H1333 V310','M1333 294 l-8 17 h16Z',steel)
text(798,485,'彩色参考图保留物体外观，两次联合采样各 36 步',23,steel)
fs.writeFileSync('paper/flow.svg',s+'</svg>\n')
cp.execFileSync('rsvg-convert',['-o','figures/flow.png','paper/flow.svg'])
