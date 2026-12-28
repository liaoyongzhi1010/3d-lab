// Export original grid cells as SVG viewports and overlay vector annotations.
const fs=require('fs'),cp=require('child_process'),observed=require('./count.cjs')
const info={
 X106:['六根球头立柱','无引导和固定引导都在 V5 多出一个球头。我们的方法在 V2、V5 各保留六个。','个',[68,38,191,134],[68,48,216,134]],
 X082:['六柱椅背','数红色竖柱，包含两侧边柱。固定引导在 V5 多出一根。我们的方法在两个视角都恢复为六根。','根',[66,68,197,105],[33,59,247,149]],
 N24:['五齿工具','无引导 V2 少一齿。固定引导补足五齿，但在齿尖间加了横杆。我们的方法保留五个分开的齿尖。','齿',[69,41,186,120],[69,41,186,120]],
 H05:['举臂玩偶','补充观察   /   比较头旁与腰旁的手。固定引导和我们的方法都恢复了一手上举的姿态。此例不计入数量修复。','',[61,43,202,184],[49,40,203,186]]
}
const navy='#132f49',slate='#496175',teal='#006c64',red='#e41d2c'
const arms=['A','F','K','GT'],titles=['无引导','固定深度引导','我们的方法','真值 GT']
function render(id,zoom){
 const [title,caption,unit,r2,r5]=info[id],data=observed[id],name=id+(zoom?'-detail':'')
 const W=zoom?1330:1576,top=zoom?124:184,H=top+(zoom?4*312:4*225)+20
 const d=[],defs=[]
 function rect(x,y,w,h,fill,stroke='none',sw=0,r=0){d.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')}
 function t(x,y,s,size=20,col=navy,bold=0,anc='start'){d.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anc+'" font-size="'+size+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+s+'</text>')}
 function pic(arm,v,x,y,w,h,roi=[0,0,320,320]){
   const key='im'+arm
   if(!defs.some(z=>z.includes('id="'+key+'"'))){
    const b=fs.readFileSync('raw/'+id+'/'+arm+'.png')
    defs.push('<image id="'+key+'" width="'+b.readUInt32BE(16)+'" height="'+b.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+b.toString('base64')+'"/>')
   }
   const [u,b,r,s]=roi
   rect(x,y,w,h,'#808080')
   d.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" viewBox="'+(v?[u+((v-1)%2)*320,b+Math.floor((v-1)/2)*320,r,s]:[0,0,640,640]).join(' ')+'"><use xlink:href="#'+key+'"/></svg>')
 }
 rect(0,0,W,H,'white')
 if(!zoom){
  pic('input',0,24,13,149,149)
  t(188,43,'输入原图',17,slate,1);t(188,76,id,19,navy,1);t(188,105,'种子 42',16,slate)
  rect(298,23,2,89,'#d4e0e5')
  t(330,58,title,34,navy,1)
  if(data){
    let pair=a=>data[a][2].length+'  /  '+data[a][5].length
    t(1552,57,'V2 与 V5      '+pair('A')+'    →    '+pair('K'),28,teal,1,'end')
  }
  t(330,101,caption,21,slate)
  for(let v=1;v<=6;v++){
   const x=209+(v-1)*225,flag=v===2||v===5
   if(flag)rect(x,139,219,37,'#fff1ef')
   t(x+109,166,'V'+v,22,flag?'#bd1c28':slate,1,'middle')
  }
 }else{
  t(22,44,title+'   /   逐个计数',30,navy,1)
  t(W-22,42,id+'     种子 42      '+(id==='X106'?'数字对准每个红球的上轮廓':'圆点标出截线上的部件中心'),19,slate,0,'end')
  for(const [j,v] of [2,5].entries())t(465+j*568,102,'V'+v,26,navy,1,'middle')
 }
 arms.forEach((arm,i)=>{
  const y=top+i*(zoom?312:225),mid=y+(zoom?151:110),tone=i===2?teal:navy
  rect(22,mid-37,5,74,i===2?teal:'#cbdae1')
  t(42,mid-6,titles[i],22,tone,1)
  if(data)t(42,mid+29,data[arm][2].length+' '+unit+'   /   '+data[arm][5].length+' '+unit,20,tone,0)
  else t(42,mid+29,i?'一手上举':'姿态存疑',19,slate)
  for(const v of (zoom?[2,5]:[1,2,3,4,5,6])){
    const flag=v===2||v===5,roi=v===2?r2:r5
    const [u,b,w,h]=roi
    if(!zoom){
      const x=209+(v-1)*225,S=219/320
      pic(arm,v,x,y,219,219)
      if(flag){
        for(let [c,k] of [['white',5.1],[red,3.1]])rect(x+S*u,y+S*b,S*w,S*h,'none',c,k,3)
        if(data){
          rect(x+8,y+180,66,31,'#10263d','white',1,6)
          t(x+41,y+203,data[arm][v].length+' '+unit,19,'white',1,'middle')
        }
      }
    }else{
      const x=v===2?186:754
      const S=Math.min(548/w,290/h),sx=x+274-w*S/2,sy=mid-h*S/2
      pic(arm,v,sx,sy,w*S,h*S,roi)
      rect(sx,sy,w*S,h*S,'none',red,2.3)
      data[arm][v].forEach(([px,py],idx)=>{
        const cx=sx+(px-u+.5)*S,cy=sy+(py-b+.5)*S,cap=id==='X106'
        const yy=cap?cy-20:cy-32
        if(!cap)d.push('<path d="M'+cx+' '+(yy+9)+' V'+cy+'" stroke="white" stroke-width="1.5"/><circle cx="'+cx+'" cy="'+cy+'" r="4.5" fill="white" stroke="#10263d" stroke-width="1.5"/>')
        d.push('<circle cx="'+cx+'" cy="'+yy+'" r="12" fill="#10263d" stroke="white" stroke-width="1.5"/>')
        t(cx,yy+6,idx+1,16,'white',1,'middle')
      })
    }
  }
 })
 const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs.join('')+'</defs>'+d.join('')+'</svg>\n'
 fs.writeFileSync('paper/'+name+'.svg',svg)
 for(const scale of [1,2])cp.execFileSync('rsvg-convert',['--unlimited','-z',String(scale),'-o',scale===1?'figures/'+name+'.png':'paper/'+name+'@2x.png','paper/'+name+'.svg'])
}
for(let folder of ['paper','figures'])fs.mkdirSync(folder,{recursive:true})
for(let id of Object.keys(info)){render(id,false);if(observed[id])render(id,true)}
