// Publication layouts only. Identical crops across methods, with fresh source PNGs at every build.
const fs=require('fs'),cp=require('child_process'),assert=require('assert')
const out='figures/'
fs.mkdirSync(out,{recursive:true})
const text=(x,y,s,n=18,col='#253c50',align='middle',weight=400)=>'<text x="'+x+'" y="'+y+'" fill="'+col+'" font-size="'+n+'" font-weight="'+weight+'" text-anchor="'+align+'">'+s+'</text>'
const open=(w,h)=>'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="white"/>'
let items=fs.readFileSync('atlas.txt','utf8').trim().split('\n').map((t,i)=>{
 let [hd,a,f,k,g,b,c,notes]=t.split('|'),[id,v,name]=hd.trim().split(' ')
 let src=require('./cases/'+id+'/source.json')
 assert(src.sha.input&&src.scale===.75&&notes)
 return {id,name,v:v.split('').map(Number),desc:[a,f,k,g],boxes:[b,c].map(x=>x.split(',').map(Number)),notes,seed:src.seed}
})
function save(svg,file,zoom=.82){
 let b=Buffer.from(svg+'</svg>'),dir=out+file
 cp.execFileSync('rsvg-convert',['--unlimited','-z',String(zoom),'-o',dir+'.png'],{input:b})
 if(process.env.PDF)cp.execFileSync('rsvg-convert',['--unlimited','-f','pdf','-o',dir+'.pdf'],{input:b})
}
function row(z,y,i,methods,mode='direct'){
 let {id,name,seed,desc,boxes,v,notes}=z
 let N=182,P=19,G=24,span=N*2+4,svg=''
 function place(arm,x,vs,marks){
   const buf=fs.readFileSync('cases/'+id+'/'+arm+'.png'),tid='p'+i+arm,W=buf.readUInt32BE(16),H=buf.readUInt32BE(20)
   assert(W===640&&H===(arm==='input'?640:960))
   svg+='<defs><image id="'+tid+'" width="'+W+'" height="'+H+'" xlink:href="data:image/png;base64,'+buf.toString('base64')+'"/></defs>'
   vs.forEach((j,l)=>{
    let ax=x+l*(N+4),vb=!j?'0 0 640 640':[(j-1)%2*320,Math.floor((j-1)/2)*320,320,320].join(' ')
    svg+='<rect x="'+ax+'" y="'+y+'" width="'+N+'" height="'+N+'" fill="#808080"/><svg x="'+ax+'" y="'+y+'" width="'+N+'" height="'+N+'" viewBox="'+vb+'"><use xlink:href="#'+tid+'"/></svg>'
    let box=marks?.[l]
    if(box)for(let [stroke,w] of [['#fff',3.6],['#ed1226',2.5]])svg+='<rect x="'+(ax+box[0]*N/320)+'" y="'+(y+box[1]*N/320)+'" width="'+(box[2]*N/320)+'" height="'+(box[3]*N/320)+'" fill="none" stroke="'+stroke+'" stroke-width="'+w+'" stroke-dasharray="9 5"/>'
    if(j)svg+=text(ax+6,y+16,'V'+j,13,'#fff','start',600)
   })
 }
 place('input',P,[0])
 svg+=text(P+N/2,y+N+24,name,18,'#15384b','middle',600)+text(P+N/2,y+N+50,id+'  ·  '+seed,16,'#4c6476')
 for(let [j,a] of methods.entries()){
   const x=P+N+G+j*(span+G)
   let marks=a==='GT'?null:boxes
   if(mode==='direct'){
    if(i<3)marks=require('./marks.json')[id]?.[a]
    else if(i<6)marks=a==='A'?boxes:null
    else if(i<9)marks=a==='F'?boxes:null
   }else if(z.marks)marks=z.marks[a]
   place(a,x,v,marks)
   svg+=text(x+span/2,y+N+24,desc[j],19,['K','robust'].includes(a)?'#006452':'#29465d','middle',600)
 }
 svg+=text(P+N+G,y+N+51,notes,17,'#415869','start')
 return svg
}
function plate(data,offset,index,title,methods,labels,mode='direct'){
 const W=220+392*methods.length,H=73+data.length*259
 let svg=open(W,H)
 svg+=text(19,32,title,23,'#15384b','start',650)+text(W-22,32,'红色虚线标出核对位置　·　每组使用相同机位',17,'#6f3542','end')
 for(let j=-1;j<methods.length;j++){
   const x=225+j*392
   if(j>=0)for(let r=0;r<data.length;r++)svg+='<line x1="'+(x-12)+'" x2="'+(x-12)+'" y1="'+(48+259*r)+'" y2="'+(262+259*r)+'" stroke="#6a8191" stroke-dasharray="7 5" stroke-width="1.5"/>'
   svg+=text(j<0?110:x+184,H-14,labels[j+1],22,['K','robust'].includes(methods[j])?'#006452':'#15384b','middle',600)
 }
 data.forEach((z,i)=>{svg+=row(z,49+259*i,offset+i,methods,mode)})
 save(svg,index)
}
const names=['数量与连接　·　两项对照均有局部缺陷','手臂与躯干　·　两种引导均有帮助','局部细节　·　改善范围有限','姿态与面部　·　错误仍然存在','动物　·　遮挡与部件缺失','玩具机械　·　检查连接与方向','轮廓歧义　·　单图证据不足','细小空隙　·　深度条件也会出错','重复部件　·　合并和误计','对照补充　·　数量与连续性']
if(require.main===module){
 fs.writeFileSync('atlas.json',JSON.stringify(items,null,2)+'\n')
 for(let j=0;j<items.length;j+=3)plate(items.slice(j,j+3),j,'plate'+String(1+j/3).padStart(2,'0'),names[j/3],['A','F','K','GT'],['输入图及种子','无引导 Zero123++','固定深度引导','跨视图复核','同机位真值'])
}
module.exports={plate,items}
