const fs=require('fs'),cp=require('child_process'),crypto=require('crypto');
process.chdir(__dirname);
const read=x=>fs.readFileSync(x),data=x=>JSON.parse(read(x)),sha=x=>crypto.createHash('sha256').update(read(x)).digest('hex');
const f='archive/inspect65/bases/H14/',r='archive/inspect65/runs/H14-42/';
const field=data('assets/F-field.json'),rec=data(r+'F.json');
if(field.source!==sha(r+'F.png')||rec.rgb!==field.source||sha('assets/F-field.png')!==field.render||rec.depth!==sha(f+'raw.png')||rec.seed!==42)throw Error('H14');
const items={rgb:[f+'input.png',640,640],depth:[f+'raw.png',640,960],gen:[r+'F.png',640,960],novel:['assets/F-field.png',1920,320]};
const ink='#142f47',mut='#476074',line='#cddce2',teal='#00695d',blue='#2458a1',orange='#aa470c',white='#ffffff',gray='#808080',back='#243a4e',tint='#f1f6fa';
const hue={A:'#445c73',F:blue,R:teal,V:'#804695'},names={A:'原始 Zero123++',F:'固定深度引导',R:'几何可靠性引导',V:'几何可靠性与可见性联合引导'};
let body,defs,W,H,k,used;
function start(w,h){W=w;H=h;body='';defs='';k=0;used={};rect(0,0,w,h,0,white)}
function rect(x,y,w,h,r,fill,stroke='none',sw=2){body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>'}
function text(x,y,s,size=26,c=ink,b=0,anchor='middle'){body+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+size+'" font-weight="'+(b?700:400)+'" fill="'+c+'">'+s+'</text>'}
function left(x,y,s,size=26,c=ink,b=0){text(x,y,s,size,c,b,'start')}
function path(d,c=mut,w=3){body+='<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round" stroke-linecap="round"/>'}
function arrow(x,y,X,c=mut){path('M'+x+' '+y+'H'+(X-9),c,3.5);body+='<path d="M'+(X-15)+' '+(y-8)+'l15 8 -15 8z" fill="'+c+'"/>'}
function down(x,y,Y,c=mut){path('M'+x+' '+y+'V'+(Y-9),c,3.5);body+='<path d="M'+(x-8)+' '+(Y-15)+'l8 15 8 -15z" fill="'+c+'"/>'}
function dot(x,y,r,c){body+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
function tile(id,v,x,y,s){
 const [p,w,h]=items[id];if(!used[id]){defs+='<image id="'+id+'" width="'+w+'" height="'+h+'" xlink:href="data:image/png;base64,'+read(p).toString('base64')+'"/>';used[id]=1}
 let t=id=='rgb'?640:320,col=(v-1)%(w/t),row=Math.floor((v-1)/(w/t)),cid='cl'+k++;
 defs+='<clipPath id="'+cid+'"><rect x="'+x+'" y="'+y+'" width="'+s+'" height="'+s+'"/></clipPath>';
 rect(x,y,s,s,0,id=='depth'?back:id=='rgb'?'#e4ebef':gray);
 body+='<g clip-path="url(#'+cid+')"><use xlink:href="#'+id+'" transform="translate('+(x-s*col)+' '+(y-s*row)+') scale('+s/t+')"/></g>';
}
function grid(id,x,y,s,cols=3){for(let v=0;v<6;v++)tile(id,v+1,x+v%cols*(s+3),y+Math.floor(v/cols)*(s+3),s)}
function box(x,y,w,h,title,note,c=ink,fill=tint){rect(x,y,w,h,15,fill,line);text(x+w/2,y+h/2-6,title,29,c,1);text(x+w/2,y+h/2+34,note,23,mut)}
function save(name){
 const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'"><defs>'+defs+'</defs><g font-family="Hiragino Sans GB, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">'+body+'</g></svg>';
 fs.writeFileSync(name+'.svg',svg);cp.execFileSync('rsvg-convert',['-w','2310','-o',name+'.png',name+'.svg'])
}
function badge(x,y,w,s,c){rect(x,y,w,47,10,c);text(x+w/2,y+32,s,23,white,1)}
function outline(x,y,w,h,c){body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="#fff9f1" stroke="'+c+'" stroke-width="2.7" stroke-dasharray="10 7" rx="18"/>'}
const mint='#ecf7f4',ice='#eef5fe',gold='#ad4e0b';
start(1890,1190);
left(45,76,'第三章    单图引导的六视图生成与三维高斯重建',45,ink,1);
text(1840,72,'实测样例    H14  伸手玩偶   /   seed 42',25,mut,0,'end');
path('M45 111H1845',line,2);
badge(46,143,210,'工作点一   已跑通',teal);
left(278,177,'共享三维几何引导六视图生成',31,ink,1);
text(1844,176,'实际推理只需一张彩色图，模型参数冻结',25,mut,0,'end');
tile('rgb',1,48,267,200);text(148,509,'输入原图',26,ink,1);
path('M255 367H295V303',blue);dot(295,367,5,blue);arrow(295,303,337,teal);
box(345,231,295,144,'TGS','预测初始 3DGS',teal,mint);
arrow(649,303,771,teal);
dot(707,303,8,gold);
body+='<path d="M707 313V399" stroke="'+gold+'" stroke-width="3" stroke-dasharray="8 6"/>';
outline(345,400,520,95,'#d68a48');
text(605,439,'工作点二   拟在渲染前校正三维几何',24,gold,1);
text(605,474,'待验证，实测 F 直接使用初始高斯',22,mut);
rect(780,221,318,154,15,mint,line);
text(939,259,'六视角深度渲染',26,teal,1);
for(let v=1;v<=6;v++)tile('depth',v,793+(v-1)*49,275,47);
text(939,354,'同一物体 · 六个机位',19,mut);
arrow(1108,303,1170,teal);
box(1179,231,319,144,'Depth ControlNet','固定引导强度 0.75',teal,mint);
arrow(1507,303,1562,teal);
rect(1571,228,274,264,16,ice,line);
text(1708,293,'Zero123++',33,blue,1);text(1708,334,'v1.1',24,mut);text(1708,397,'联合生成六视图',25,ink,1);text(1708,441,'去噪 36 步',23,mut);
path('M295 367V552H1586',blue,3.5);path('M1586 552H1708V515',blue,3.5);
body+='<path d="M1700 519l8 -17 8 17z" fill="'+blue+'"/>';
rect(661,523,690,50,10,white);text(1006,561,'同一张原图经图像编码器和 VAE 提供外观条件',25,blue,1);
path('M45 599H1845',line,2);
left(46,654,'下游重建     用生成的六视图重新估计三维高斯',30,ink,1);
grid('gen',50,688,106);text(211,943,'六张生成图',25,ink,1);
arrow(387,798,462);
box(473,724,300,148,'U²-Net','分割前景并合成白底',ink,tint);
arrow(785,798,861);
box(872,724,358,148,'FreeSplatter-O','从六张图独立重建',teal,mint);
arrow(1242,798,1328);
tile('novel',1,1342,688,216);tile('novel',2,1564,688,216);text(1561,943,'最终 3DGS 的两个新视角',25,ink,1);
rect(45,990,1800,163,18,'#f0f3f8');
badge(71,1015,216,'正在做的诊断',mut);left(313,1049,'固定生成器，只换深度条件，检查哪些冲突仍然存在',28,ink,1);
left(74,1117,'F   TGS 预测深度',25,teal,1);
left(402,1117,'D   共同前景内换为真值深度',25,mut,1);
left(880,1117,'O   完整真值深度和前景',25,mut,1);
left(1336,1117,'D、O 仅用于诊断，不参与实际推理',23,gold,1);
save('current-pipeline');
