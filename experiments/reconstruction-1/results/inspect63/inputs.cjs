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

const names={X112:'木桩玩具',X124:'小狗拖车',X215:'玩具马',X230:'马克杯',g06:'烘焙器具',g07:'桌椅套装',g08:'木制拖车',peg:'九孔木板',plane:'玩具飞机',rotor:'螺旋桨',spatula:'锅铲',X082:'六柱椅背',X106:'球头立柱',N24:'五齿工具'}
start(1692,711)
for(let [j,[key,name]] of Object.entries(names).entries()){
 let x=12+(j%7)*239,y=78+352*Math.floor(j/7)
 if([0,7,11].includes(j)){
   let end=j===0?1660:j===7?944:700
   txt(x,y-34,j===0?'实物扫描渲染':j===7?'实物照片抠图':'合成诊断物体',28,navy,1)
   rect(x,y-20,end,3,j===11?'#c67844':teal)
 }
 draw('../inspect61/data/'+key+'/input.png',key,x,y,227,227,0,[0,0,640,640])
 txt(x+114,y+262,name+'   '+key,21,navy,0,'middle')
}
finish('inputs')
