// Lay out original PNGs, with review boxes stored separately. No image synthesis.
const fs=require('fs'),cp=require('child_process'),items={
T10:['三脚凳   /   观察凳面下方连接点','V2 和 V4 都能看见四条腿，两侧共同画错。比较固定引导与局部调节能否保持三条。',{2:[47,78,224,189],4:[48,85,229,187],6:[48,85,229,187]}],
T10s2718:['三脚凳   /   另一个种子','观察 V2、V4 的连接点与腿尖。只看重合的轮廓，容易把遮挡误判为缺腿。',{2:[47,78,224,189],4:[48,85,229,187],6:[48,85,229,187]}],
N10:['五头灯','注意灯头与支架之间是否出现多余连接。',{2:[57,59,206,98],5:[47,53,225,94]}],
G09:['木制玩偶','观察橙色帽子与下方头部之间的连接。',{1:[92,44,124,125],5:[86,44,151,120]}],
H14:['举手玩偶','检查手与胳膊、胳膊与身体在不同角度的连接。',{1:[172,67,95,85],2:[170,61,112,99],4:[37,68,110,102],5:[53,86,107,96]}],
X210:['圆桌','检查桌面底部的突起与支撑结构。',{2:[95,127,140,115],3:[105,118,108,87]}],
N18:['七柱长椅','核对椅背立柱是否粘连。',{1:[35,44,230,133],5:[34,43,225,119]}],
H19:['反向举臂玩偶','检查头部正面与背面。三维轮廓不能直接决定脸部朝向。',{3:[96,70,127,108],5:[82,61,123,99]}]
}
function render(key,hi){
 const id=key,n=key==='T10s2718'?2718:42,prefix='diagnosis/'+key+'/',[title,sub,box]=items[key],g=true
 const arms=['A','F','J',...(g?['GT']:[])]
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
 label(194,47,title,30,navy,1);label(1535,45,'探索记录  /  主表之外',19,teal,1,'end');label(194,82,'补充诊断'+'     /     输入见左图     /     种子 '+n+'     /     36 步',17,muted)
 label(194,119,sub,20,navy)
 for(let v=1;v<=6;v++){
   const x=194+(v-1)*224
   if(box[v])rect(x,136,218,37,'#fff1ef')
   label(x+109,162,'V'+v,22,box[v]?'#c01b27':muted,1,'middle')
 }
 arms.forEach((a,j)=>{
   const y=182+224*j
   image(a+'.png',a)
   const text={A:'无引导',F:'固定深度引导',J:'局部调节',GT:'真值 GT'}[a]
   rect(18,y+75,5,66,a==='J'?teal:'#d4e0e7')
   label(36,y+102,text,22,a==='J'?teal:navy,1)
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
 fs.mkdirSync('figures',{recursive:true})
 cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+key+'.png'],{input:svg})
 if(hi){
  fs.mkdirSync('paper',{recursive:true})
  fs.writeFileSync('paper/'+key+'.svg',svg)
  cp.execFileSync('rsvg-convert',['--unlimited','-z','2','-o','paper/'+key+'@2x.png'],{input:svg})
 }
}
for(let k of process.argv.length>2?process.argv.slice(2):Object.keys(items))if(fs.existsSync('diagnosis/'+k+'/J.json'))render(k,process.env.HI)
