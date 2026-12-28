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
start(1536,1182)
txt(22,46,'同一次生成，换个角度会多出一个部件吗？',32,navy,1)
txt(1512,44,'诊断例  /  种子 42  /  V2 与 V5',20,grey,0,'end')
let specs=[
 ['X106','球头立柱',[[65,39,194,124],[79,48,194,124]],[6,7,6,7,6,6,6,6],'固定引导保留了第七个球头，跨视图复核后两个视角均为六个。'],
 ['X082','六柱椅背',[[48,46,235,150],[39,58,235,150]],[5,4,6,7,6,6,6,6],'数红色竖柱，包含边柱。数量恢复后，全图指标仍逊于固定引导。'],
 ['N24','五齿工具',[[69,47,185,118],[69,42,185,118]],[4,5,5,5,5,5,5,5],'固定引导已经补齐五齿，跨视图复核进一步消除了齿尖间的多余横杆。']
]
for(let [j,name] of ['输入','无引导','固定深度引导','我们的方法','真值 GT'].entries()){
 if(j===3)rect(864,62,317,42,'#e2f5f1')
 txt(j===0?94:200+(j-1)*330+160,92,name,23,j===3?teal:navy,1,'middle')
}
for(let [i,[id,title,regions,nums,note]] of specs.entries()){
 let top=115+i*350
 rect(20,top,1496,2,'#d9e3ea')
 txt(22,top+32,title,23,navy,1);txt(200,top+32,note,19,grey)
 draw('data/'+id+'/input.png','src'+id,20,top+110,146,146,0,[0,0,640,640])
 txt(93,top+281,id,16,grey,0,'middle')
 for(const [l,v] of [2,5].entries()){
   const y=top+49+l*148
   txt(198,y+76,'V'+v,18,grey,1,'end')
   for(let [j,a] of ['A','F','K','GT'].entries()){
     let x=216+330*j
     const ref=id+a,p=a==='GT'?'truth/'+id+'/GT.png':'runs/'+id+'-42/'+a+'.png'
     draw(p,ref,x,y,314,138,v,regions[l])
     let count=nums[2*j+l],bad=count!==nums.at(-1)||(id==='N24'&&a==='F')
     if(bad)rect(x+2,y+2,310,134,'none',red,3.4)
     rect(x+6,y+6,30,30,bad?'#b31424':j===2?teal:navy)
     txt(x+21,y+28,count,20,'white',1,'middle')
   }
 }
}
finish('parts')
