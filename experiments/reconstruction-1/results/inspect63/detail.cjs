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
 svg+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" viewBox="'+[u+(v?(v-1)%2*320:0),b+(v?Math.floor((v-1)/2)*320:0),r,s].join(' ')+'"><use xlink:href="#'+ref+'"/></svg>'
}
function finish(name){
 fs.writeFileSync('paper/'+name+'.svg',svg+'</svg>\n')
 for(const z of [1,2])cp.execFileSync('rsvg-convert',['--unlimited','-z',String(z),'-o',(z===1?'figures/':'paper/')+name+(z===1?'':'@2x')+'.png','paper/'+name+'.svg'])
}

function panel(code,seed,views,box,labels,idx,desc,key,extra=false){
 const data=extra?'diagnosis/'+code+'/':'../inspect61/data/'+code+'/',d=extra?data:'../inspect61/runs/'+code+'-'+seed+'/'
 start(1696,774)
 rect(20,22,8,42,teal);txt(44,57,desc,32,navy,1)
 txt(1660,54,code+'   /   种子 '+seed,22,grey,0,'end')
 draw(data+'input.png','input',18,210,210,210,0,[0,0,640,640]);txt(123,463,'输入原图',24,navy,1,'middle')
 let sides=['A','F','J','GT']
 for(let [k,arm] of sides.entries()){
   let x=285+351*k
   const file=arm==='GT'&&!extra?'../inspect61/truth/'+code+'/GT.png':d+arm+'.png'
   txt(x+170,121,['无引导','固定深度引导','局部减弱','同机位真值'][k],26,k===2?teal:navy,1,'middle')
   for(let j=0;j<2;j++){
     let y=142+311*j,v=views[j]
     if(!k)txt(275,y+128,'V'+v,21,grey,1,'end')
     draw(file,arm,x,y,340,235,v,box[j])
     if(idx.includes(k*2+j))svg+='<rect x="'+(x+6)+'" y="'+(y+6)+'" width="328" height="223" fill="none" stroke="'+red+'" stroke-width="3.5" stroke-dasharray="12 6"/>'
     txt(x+170,y+273,labels[k*2+j],23,idx.includes(k*2+j)?red:k===2?teal:navy,1,'middle')
   }
 }
 finish(key)
}
panel('N24',42,[2,5],[[53,35,218,151],[53,35,218,151]],['少一齿','五齿','五齿，顶部有横杆','五齿，顶部有横杆','五齿分开','五齿分开','五齿分开','五齿分开'],[0,2,3],'五齿工具　｜　看齿尖是否被横杆连在一起','fork')
panel('X082',42,[2,5],[[25,50,263,182],[25,50,263,182]],['五柱','四柱','六柱','七柱','六柱','六柱','六柱','六柱'],[0,1,3],'椅背　｜　比较两侧红色立柱，计入两根边柱','chair')
