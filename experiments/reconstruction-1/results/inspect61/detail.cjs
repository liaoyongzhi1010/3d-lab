// Full seed inventory for two facing cameras. Rows come from the original grids.
const fs=require('fs'),cp=require('child_process')
const navy='#132d46',grey='#4f6576',teal='#00685f',red='#d91e30'
for(let id of ['X106','X082','N24']){
 let spec={X106:['球头立柱','数相邻红色球头的顶部。轮廓接触时结合下方立柱核对。',37,209],X082:['六柱椅背','数上下贯通的红色立柱，包含两侧边柱。短柱残片需另记。',39,192],N24:['五齿工具','同时检查齿身数量和齿尖之间的横杆。整段粘连时不按单条截线下结论。',16,186]}[id]
 let w=1540,h=1440
 let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" font-family="Hiragino Sans GB,sans-serif" width="'+w+'" height="'+h+'">'
 function box(x,y,w,h,c,s="none",th=1){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+s+'" stroke-width="'+th+'"/>'}
 function lab(x,y,s,sz=22,c=navy,b=0,a='start'){svg+='<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+sz+'" font-weight="'+(b?700:400)+'" text-anchor="'+a+'">'+s+'</text>'}
 box(0,0,w,h,'white')
 lab(27,46,spec[0]+'　/　三次配对复测',31,navy,1)
 lab(27,82,spec[1],20,grey)
 let arms=['A','F','J','K','GT']
 arms.forEach((a,j)=>{let x=141+278*j;lab(x+137,133,['无引导','固定深度引导','单视图调节','跨视图复核','同机位真值'][j],23,j===3?teal:navy,1,'middle')})
 for(let [l,n] of [42,123,2026].entries()){
  let y0=154+l*414
  box(16,y0,108,399,'#eff4f7')
  lab(70,y0+174,'种子',17,grey,0,'middle')
  lab(70,y0+207,n,24,navy,1,'middle')
  for(let [j,a] of arms.entries()){
   let p=a==='GT'?'truth/'+id+'/GT.png':'runs/'+id+'-'+n+'/'+a+'.png'
   if(!fs.existsSync(p))continue
   let name='r'+j+'_'+l
   svg+='<defs><image id="'+name+'" width="640" height="960" xlink:href="data:image/png;base64,'+fs.readFileSync(p).toString('base64')+'"/></defs>'
   for(let [z,v] of [2,5].entries()){
    let x=141+j*278,y=y0+201*z
    if(j===0)lab(70,y+100,'V'+v,24,red,1,'middle')
    let top=spec[2]-(id==='X106'?12:0),H=208
    svg+='<svg x="'+x+'" y="'+y+'" width="273" height="197" viewBox="'+[(v===2?320:0)+16,(v===2?0:640)+top,288,H].join(' ')+'"><use xlink:href="#'+name+'"/></svg>'
    if(a==='K')box(x,y,273,197,'none',teal,3)
   }
  }
 }
 lab(20,1421,'同一行使用相同的相机和裁剪范围。局部放大供判读，完整六视图与原始输出见图册。',18,grey)
 let f='seeds-'+id
 fs.writeFileSync('paper/'+f+'.svg',svg+'</svg>\n')
 cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/'+f+'.png','paper/'+f+'.svg'])
}
