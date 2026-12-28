// Lay out original PNGs, with review boxes stored separately. No image synthesis.
const fs=require('fs'),cp=require('child_process'),items=JSON.parse(fs.readFileSync('labels.json'))
const notes={X215:'对照后腿和躯干的连接。近腿挡住远腿时，只比较能看清的轮廓。',X082:'检查两侧竖柱的数量，包含两根边柱。断开的片段不能当作完整立柱。',N24:'同时核对齿数和齿尖是否相连。数量相同也可能保留错误的连接。',X106:'从 V2、V5 检查同一排球头的数量，观察引入深度后能否恢复为六个。',X230:'观察杯把和杯身相接的地方。正对杯把时，轮廓重叠不能证明缺失。',peg:'侧面和底面出现密集假孔时，轮廓的一致性仍有可能提高。',X124:'检查车轮、头部和拖绳的位置，斜视中可见的远侧轮子不直接计为多轮。',spatula:'比较铲柄与铲面的连接位置，尤其注意 V1 和 V3 的铲颈。',rotor:'比较叶片数与中心轴的位置，叶片重叠的机位不用于直接计数。'}
function render(key,hi){
 const [id,n]=key.split('-'),prefix='../inspect61/',[title,sub,marks]=items[key],g=fs.existsSync(prefix+'truth/'+id+'/GT.png'),box=marks||{}
 const arms=['A','F',...(g?['GT']:[])]
 const W=1560,H=182+arms.length*224+22
 let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB, sans-serif" width="'+W+'" height="'+H+'">'
 const navy='#122e46',muted='#50687e',teal='#006c62',red='#e72431'
 function rect(x,y,w,h,c,s='none',sz=0){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+s+'" stroke-width="'+sz+'"/>'}
 function label(x,y,s,sz=20,c=navy,b=0,anchor='start'){svg+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+sz+'" fill="'+c+'" font-weight="'+(b?700:400)+'">'+s+'</text>'}
 function image(file,name){
   const b=fs.readFileSync(prefix+file)
   svg+='<defs><image id="i'+name+'" width="'+b.readUInt32BE(16)+'" height="'+b.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+b.toString('base64')+'"/></defs>'
 }
 function draw(k,x,y,v,size){
    rect(x,y,size,size,'#808080')
    svg+='<svg x="'+x+'" y="'+y+'" width="'+size+'" height="'+size+'" viewBox="'+(v?[((v-1)%2)*320,Math.floor((v-1)/2)*320,320,320].join(' '):'0 0 640 640')+'"><use xlink:href="#i'+k+'"/></svg>'
 }
 rect(0,0,W,H,'white');image('data/'+id+'/input.png','src');draw('src',17,14,0,149)
 label(194,47,title,30,navy,1);label(1535,45,'共享深度消融  /  六个机位',19,teal,1,'end');label(194,82,(['X082','X106','N24','N24'].includes(id)?'合成诊断物体':g?'GSO  ·  实物扫描渲染':'YCB  ·  实拍抠图')+'     /     输入见左图     /     种子 '+n+'     /     36 步',17,muted)
 label(194,119,notes[id]||'同一个机位逐行比较。红框标出需要核对的区域，遮挡导致的不可见部件不作缺失处理。',20,navy)
 for(let v=1;v<=6;v++){
   const x=194+(v-1)*224
   if(box[v])rect(x,136,218,37,'#fff1ef')
   label(x+109,162,'V'+v,22,box[v]?'#c01b27':muted,1,'middle')
 }
 arms.forEach((a,j)=>{
   const y=182+224*j
   image(a==='GT'?'truth/'+id+'/GT.png':'runs/'+key+'/'+a+'.png',a)
   const text={A:'无引导',F:'固定深度引导',J:'局部调节',GT:'真值 GT'}[a]
   rect(18,y+75,5,66,a==='F'?teal:'#d4e0e7')
   label(36,y+102,text,22,a==='F'?teal:navy,1)
   label(36,y+132,{A:'Zero123++',F:'固定 0.75',J:'空间权重',GT:'同机位渲染'}[a],18,muted)
   for(let v=1;v<=6;v++){
     let x=194+224*(v-1),s=218/320
     draw(a,x,y,v,218)
     if(!box[v])continue
     const coords=box[v][a]||box[v]
     if(!Array.isArray(coords))continue
     const [u,b,w,h]=coords
     for(const [c,sw] of [['white',4.5],[red,2.8]])rect(x+u*s,y+b*s,w*s,h*s,'none',c,sw)
   }
 })
 svg+='</svg>\n'
 fs.mkdirSync('paired',{recursive:true})
 cp.execFileSync('rsvg-convert',['--unlimited','-o','paired/'+key+'.png'],{input:svg})
 if(hi){
  fs.mkdirSync('paper',{recursive:true})
  fs.writeFileSync('paper/'+key+'.svg',svg)
  cp.execFileSync('rsvg-convert',['--unlimited','-z','2','-o','paper/'+key+'@2x.png'],{input:svg})
 }
}
for(let k of process.argv.length>2?process.argv.slice(2):Object.keys(items))render(k,process.env.HI)
