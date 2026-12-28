// Every method panel references the original file. No masking, color remap or retouching.
const fs=require('fs'),cp=require('child_process')
const samples=[
 ['X106-42',[2,5],{A:[null,[88,48,185,105]],F:[null,[84,79,174,91]]},['6','7','6','7','6','6','6','6'],[24,21,280]],
 ['X082-42',[2,5],{A:[[101,77,128,75],[65,68,172,128]],F:[null,[47,76,222,117]]},['5','4','6','7','6','6','6','6'],[20,26,280]],
 ['N24-42',[2,5],{A:[[100,49,124,99],null],F:[[82,48,158,59],[78,46,177,55]]},['4','5','5 + 横杆','5 + 横杆','5','5','5','5'],[25,24,270]]]
function make(rows,key,showNotes=true,withGT=true){
 const methods=withGT?['A','F','GT']:['A','F','J']
 const N=225,G=24,P=17,span=2*N+4,W=2*P+N+methods.length*(span+G),height=N+(showNotes?41:8),H=2*P+height*rows.length+54
 let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="white"/>'
 function label(x,y,s,n,col='#172f44',strong=true){svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" font-weight="'+(strong?600:400)+'" fill="'+col+'" text-anchor="middle">'+s+'</text>'}
 function draw(path,x,y,v,box,crop,code){
   let img=fs.readFileSync(path),cl='#e51123'
   if(v===0)svg+='<defs><image id="'+code+'" width="'+img.readUInt32BE(16)+'" height="'+img.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+img.toString('base64')+'"/></defs>'
   const [u,b,w]=crop,vb=v===0?'0 0 640 640':[(v-1)%2*320+u,Math.floor((v-1)/2)*320+b,w,w].join(' ')
   svg+='<rect x="'+x+'" y="'+y+'" width="'+N+'" height="'+N+'" fill="#808080"/><svg x="'+x+'" y="'+y+'" viewBox="'+vb+'" width="'+N+'" height="'+N+'"><use xlink:href="#'+code+'"/></svg>'
   if(box)for(let [s,sw] of [['white',4],[cl,3]])svg+='<rect x="'+(x+(box[0]-u)*N/w)+'" y="'+(y+(box[1]-b)*N/w)+'" width="'+box[2]*N/w+'" height="'+box[3]*N/w+'" fill="none" stroke="'+s+'" stroke-width="'+sw+'" stroke-dasharray="10 6"/>'
 }
 for(let [r,[key,views,marks,notes,crop]] of rows.entries()){
   let [id,seed]=key.split('-'),y=P+height*r,code='src'+r
   let diag=fs.existsSync('diagnosis/'+id+'/input.png');draw(diag?'diagnosis/'+id+'/input.png':'../inspect61/data/'+id+'/input.png',P,y,0,null,crop,code)
   if(showNotes)label(P+N/2,y+N+26,id+'  ·  '+seed,18,'#52687a',false)
   for(let [j,a] of methods.entries()){
    let file=diag?'diagnosis/'+id+'/'+a+'.png':a==='GT'?'../inspect61/truth/'+id+'/GT.png':'../inspect61/runs/'+key+'/'+a+'.png'
    let img=fs.readFileSync(file);code='m'+j+'r'+r
    svg+='<defs><image id="'+code+'" width="640" height="960" xlink:href="data:image/png;base64,'+img.toString('base64')+'"/></defs>'
    for(let [z,v] of views.entries()){
      const x=P+N+G+(span+G)*j+(N+4)*z,box=marks[a]?.[z]
      draw(file,x,y,v,box,crop,code)
      if(showNotes)label(x+N/2,y+N+26,'V'+v+(notes?.[2*j+z]?' · '+notes[2*j+z]+(notes[2*j+z].length===1?({X106:' 个',X082:' 柱',N24:' 齿'}[id]||''):''):''),20,box?'#c11d27':a==='F'?'#00695b':'#314a60',!!box||a==='F')
    }
   }
 }
 label(P+N/2,H-23,showNotes?'输入图':'Input',27)
 methods.forEach((a,j)=>{
   let x=P+N+G+(span+G)*j
   svg+='<line x1="'+(x-G/2)+'" y1="10" x2="'+(x-G/2)+'" y2="'+(H-63)+'" stroke="#52687a" stroke-width="1.5" stroke-dasharray="8 7"/>'
   label(x+span/2,H-23,(showNotes?{A:'Zero123++ 无引导',F:'共享深度引导',J:'局部调节（本文）',GT:'真实值 GT'}:{A:'Zero123++',F:'Fixed depth guidance',J:'Ours',GT:'Ground truth'})[a],27,a==='F'?'#00695b':'#172f44')
 })
 const file='paper/'+key+'.svg'
 fs.writeFileSync(file,svg+'</svg>\n')
 for(let [path,zoom] of [['figures/'+key+'.png',.77],['paper/'+key+'@2x.png',2]])cp.execFileSync('rsvg-convert',['--unlimited','-z',String(zoom),'-o',path,file])
}
make([
 ['X215-123',[1,2],{A:[null,[24,107,112,169]]},['后蹄可见','后腿截断','后蹄可见','后腿出现','完整后腿','完整后腿'],[0,0,320]],
 ['H14-42',[1,4],{A:[[171,65,99,92],[38,69,108,105]]},['手臂悬空','手臂悬空','手臂相连','手臂相连','手臂相连','手臂相连'],[22,19,276]],
 ['T10-42',[2,4],{A:[[52,93,221,184],[44,89,232,184]]},['四条腿','四条腿','三条腿','三条腿','三条腿','三条腿'],[16,15,290]],
 ['H19-42',[3,5],{A:[[96,70,127,108],null],F:[[96,70,127,108],null]},['后脑有脸','正脸','后脑仍有脸','正脸','后脑无脸','正脸'],[19,13,288]]
],'different')
