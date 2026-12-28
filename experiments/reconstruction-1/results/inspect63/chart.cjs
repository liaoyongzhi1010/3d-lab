// Paired, registered crops of the original 320 px tiles in the same two cameras.
const fs=require('fs'),cp=require('child_process')
let svg
const navy='#15334c',teal='#006b64',grey='#4d6477',red='#d82432'
function start(w,h){
 svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'" font-family="Hiragino Sans GB, sans-serif"><rect fill="white" width="100%" height="100%"/>'
}
function txt(x,y,t,s=22,c=navy,b=0,anchor='start'){svg+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+s+'" font-weight="'+(b?700:400)+'" fill="'+c+'">'+t+'</text>'}
function rect(x,y,w,h,c,line='none',t=0){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+line+'" stroke-width="'+t+'"/>'}
function draw(p,ref,x,y,w,h,v,box){
 if(!svg.includes('id="'+ref+'"')){
 const raw=fs.readFileSync(p)
 svg+='<defs><image id="'+ref+'" width="'+raw.readUInt32BE(16)+'" height="'+raw.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+raw.toString('base64')+'"/></defs>'
 }
 let [u,b,r,s]=box
 rect(x,y,w,h,'#808080')
 svg+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" viewBox="'+[u+(v===2?320:0),b+(v===5?640:0),r,s].join(' ')+'"><use xlink:href="#'+ref+'"/></svg>'
}
function finish(name){
 fs.writeFileSync('paper/'+name+'.svg',svg+'</svg>\n')
 for(const z of [1,2])cp.execFileSync('rsvg-convert',['--unlimited','-z',String(z),'-o',(z===1?'figures/':'paper/')+name+(z===1?'':'@2x')+'.png','paper/'+name+'.svg'])
}

const names={X112:'木桩玩具',X124:'小狗拖车',X215:'玩具马',X230:'马克杯',g06:'烘焙器具',g07:'桌椅套装',g08:'木制拖车',peg:'九孔木板',plane:'玩具飞机',rotor:'螺旋桨',spatula:'锅铲'}
const records=fs.readFileSync('scores.csv','utf8').trim().split('\n').slice(1).map(x=>x.trim().split(','))
start(1590,940)
txt(23,50,'不同物体的轮廓不相容率',35,navy,1);txt(1560,48,'每件物体取三个种子的平均值   /   越低越好',22,grey,0,'end')
let base=282,w=285
for(let i=0;i<=6;i++){
 const x=base+w*i/2
 rect(x,134,2,713,'#dfe7ed')
 txt(x,113,(i*.5).toFixed(1)+'%',19,grey,0,'middle')
}
for(let [j,s] of ['无引导','共享深度','下降次数'].entries())txt(1242+j*121,113,s,22,j===1?teal:grey,1,'middle')
for(let [j,[key,name]] of Object.entries(names).entries()){
 let y=168+j*63+(j>6?20:0),tr=records.filter(r=>r[1]===key)
 if(j===7)rect(22,y-43,1540,2,'#b5c8d5')
 if(j===0||j===7)txt(21,y+6,j?'实拍':'扫描',21,grey,1)
 txt(247,y+8,name,24,navy,0,'end')
 let [a,f]=['A','F'].map(k=>tr.filter(r=>r[3]===k).map(r=>Number(r[8])*100))
 const mean=v=>v.reduce((a,b)=>a+b)/v.length
 const l=base+w*mean(a),r=base+w*mean(f),c=l>r?teal:'#cb5122'
 rect(Math.min(l,r),y-2,Math.abs(l-r),4,'#94a9b6')
 for(let [h,col] of [[l,grey],[r,c]])svg+='<circle cx="'+h+'" cy="'+y+'" r="10" fill="'+col+'" stroke="#fff" stroke-width="2"/>'
 txt(1242,y+8,mean(a).toFixed(3),23,grey,0,'middle')
 txt(1363,y+8,mean(f).toFixed(3),23,c,1,'middle')
 txt(1484,y+8,a.filter((x,k)=>x>f[k]).length+' / 3',23,navy,0,'middle')
}
txt(23,912,'灰点为无引导，青点为加入深度后下降，橙点为上升。锅铲有两次下降，另一次的上升幅度使均值变差。',23,grey)
finish('silhouette')
