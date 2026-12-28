// Draw directly from the recomputed aggregated records.
const fs=require('fs'),cp=require('child_process')
function read(key){
 let rows=fs.readFileSync('tables/'+key+'.csv','utf8').trim().split('\n'),header=rows.shift().split(',')
 return rows.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[header[i],v])))
}
const P=read('paired'),S=read('summary'),O=read('objects'),names=require('./labels.json')
const ink='#12314b',grey='#536d7e',teal='#007566',orange='#ba4828',border='#d6e2ec'
let svg=''
function start(w,h){svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="white"/>'}
function b(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function t(x,y,s,n=20,c=ink,wt=0,a='start'){svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+c+'" font-weight="'+(wt?700:400)+'" text-anchor="'+a+'">'+s+'</text>'}
function line(x,y,u,v,c=border,a=1){svg+='<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+a+'"/>'}
function dot(x,y,r,c){svg+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
function save(k){
 let f='paper/'+k+'.svg';fs.writeFileSync(f,svg+'</svg>\n')
 cp.execFileSync('rsvg-convert',['-o','figures/'+k+'.png',f])
 cp.execFileSync('rsvg-convert',['-z','2','-o','paper/'+k+'@2x.png',f])
}
const rows=read('gap_summary').filter(x=>x.tol==='0' && !['GSO','synthetic'].includes(x.group)).sort((a,b)=>a.K_ratio-b.K_ratio)
start(1400,788)
t(26,45,'候选区域中有多少像素落在真值背景上？',33,ink,1)
t(26,84,'在同机位真值中属于背景的像素比例。每行汇总 3 个种子 × 6 个机位。数字越大，候选区域中的误报越少。',21,grey)
const tx=p=>315+1100*p
for(let q=0;q<=60;q+=10){
  const x=tx(q/100)
  line(x,158,x,735,border);t(x,143,q+'%',18,grey,0,'middle')
}
t(28,141,'输入',21,ink,1)
t(1080,141,'单视图 J',20,grey,1,'middle')
t(1192,141,'复核 K',20,teal,1,'middle')
t(1330,141,'保留面积',20,ink,1,'middle')
const nn={X215:'玩具马',g07:'木制桌椅',g08:'木制拖车',X230:'蓝色杯子',X124:'小狗拖车',X112:'敲击玩具',g06:'烘焙器具',N24:'五齿工具',X082:'六柱椅背',X106:'球头立柱'}
const fmt=v=>(100*v).toFixed(1)+'%'
for(let [j,r] of rows.entries()){
 const y=193+j*56
 t(28,y+6,nn[r.group],22,ink,1);t(175,y+6,r.group,18,grey)
 line(tx(r.J_ratio),y,tx(r.K_ratio),y,'#a9bdc8',5);dot(tx(r.J_ratio),y,9,grey);dot(tx(r.K_ratio),y,7,teal)
 t(1080,y+6,fmt(r.J_ratio),20,grey,0,'middle');t(1192,y+6,fmt(r.K_ratio),20,teal,1,'middle');t(1330,y+6,fmt(r.K/r.J),20,ink,0,'middle')
}
t(28,764,'保留面积为 K 的候选面积占 J 的比例。判读采用原始真值轮廓，尚未对轮廓作扩张。',18,grey)
save('gaps')
