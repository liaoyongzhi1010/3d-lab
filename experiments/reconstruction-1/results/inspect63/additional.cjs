// Lay out original PNGs, with review boxes stored separately. No image synthesis.
const fs=require('fs'),cp=require('child_process'),items=JSON.parse(fs.readFileSync('labels.json'))
const locations=JSON.parse(fs.readFileSync('locations.json'))
function render(id){
 const prefix='../inspect62/cases/'+id+'/', n=42,b=locations[id],title=b.name+'  /  '+id, box={}
 for(let [j,v] of b.v.entries()){
   box[v]={}
   for(let a of ['A','F']) if(b[a][j])box[v][a]=b[a][j]
 }
 const arms=['A','F','GT']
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
 rect(0,0,W,H,'white');image('input.png','src');draw('src',17,14,0,149)
 label(194,47,title,30,navy,1);label(1535,45,'共享深度消融  /  六个机位',19,teal,1,'end');label(194,82,'补充输入    /    随机种子 42    /    36 步',21,muted)
 label(194,119,'红框标出观察区域。同一机位下比较前景、部件连接和遮挡，避免将轮廓重叠直接计作缺失。',19,navy)
 for(let v=1;v<=6;v++){
   const x=194+(v-1)*224
   if(box[v])rect(x,136,218,37,'#fff1ef')
   label(x+109,162,'V'+v,22,box[v]?'#c01b27':muted,1,'middle')
 }
 arms.forEach((a,j)=>{
   const y=182+224*j
   image(a+'.png',a)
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
 fs.mkdirSync('checks/other',{recursive:true})
 cp.execFileSync('rsvg-convert',['--unlimited','-o','checks/other/'+id+'.png'],{input:svg})

}
for(const id of Object.keys(locations))render(id)

const dataset=Object.keys(locations),scores=JSON.parse(fs.readFileSync('additional.json'))
let files=[]
for(let j=0;j<dataset.length;j+=2){
 let b=27,pairs=dataset.slice(j,j+2),h=876,hr=h+90,W=1614,H=hr*pairs.length+164
 let s='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="white"/>'
 function t(x,y,str,z,col='#15344a',bold=true){s+='<text x="'+x+'" y="'+y+'" font-size="'+z+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+str+'</text>'}
 t(32,61,'补充对照   /   35 张不同输入',38)
 t(1103,56,'无引导 → 共享深度    ·    '+(1+j/2)+' / 18',26,'#006c67')
 for(let [p,r] of pairs.entries()){
   let id=r,y=91+hr*p
   let file=fs.readFileSync('checks/other/'+id+'.png')
   s+='<rect x="27" y="'+y+'" width="1560" height="3" fill="#aec7d3"/><image x="'+b+'" y="'+(y+12)+'" width="1560" height="'+h+'" xlink:href="data:image/png;base64,'+file.toString('base64')+'"/>'
   const z=y+h+51,v=k=>['A','F'].map(a=>{let n=scores[id][a][{8:'err1',5:'met3r',6:'lpips'}[k]].reduce((a,b)=>a+b)/6;return k===8?(n*100).toFixed(3)+'%':n.toFixed(4)}).join(' → ')
   t(44,z,id,24,'#006a64')
   t(295,z,'轮廓不相容率   '+v(8),23,'#375469',false)
   t(788,z,'MEt3R   '+v(5),23,'#375469',false)
   t(1190,z,true?'LPIPS   '+v(6):'无对应真值',23,'#375469',false)
 }
 t(34,H-31,'三项误差均越低越好。红框用于标出观察区域。每张输入只取种子 42，多种姿态可能来自同一设计。',22,'#50667b',false)
 let path='checks/extra'+j+'.pdf'
 cp.execFileSync('rsvg-convert',['--unlimited','-f','pdf','-o',path],{input:s+'</svg>'})
 files.push(path)
}
cp.execFileSync('pdfunite',[...files,'additional.pdf'])
