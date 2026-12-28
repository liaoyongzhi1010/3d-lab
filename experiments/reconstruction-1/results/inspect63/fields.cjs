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
 svg+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" viewBox="'+[u+(v?320*(v-1):0),b,r,s].join(' ')+'"><use xlink:href="#'+ref+'"/></svg>'
}
function finish(name){
 fs.writeFileSync('paper/'+name+'.svg',svg+'</svg>\n')
 for(const z of [1,2])cp.execFileSync('rsvg-convert',['--unlimited','-z',String(z),'-o',(z===1?'figures/':'paper/')+name+(z===1?'':'@2x')+'.png','paper/'+name+'.svg'])
}

const names=['X215-123','X230-0','X124-42','N24-42','X082-42','X106-42']
for(let [j,id] of names.entries()){
 let d='fields/'+id+'/'
 if(!fs.existsSync(d+'F-field.png'))continue
 start(1840,724)
 txt(16,49,['玩具马','马克杯','小狗拖车','五齿工具','六柱椅背','球头立柱'][j]+'   /   最终 3DGS 的新视角渲染',31,navy,1)
 txt(1815,47,'FreeSplatter-O     /     '+id,22,grey,0,'end')
 let positions=JSON.parse(fs.readFileSync(d+'F-field.json')).angles
 for(let [a,k] of ['A','F'].entries()){
  const y=127+a*278
  txt(15,y+125,a?'共享深度':'无引导',25,a?teal:navy,1)
  txt(15,y+161,'重建高斯',21,grey)
  for(let [l,[az,el]] of positions.entries()){
    let x=163+l*278
    if(!a)txt(x+136,103,az+'°  /  '+el+'°',22,grey,0,'middle')
    draw(d+k+'-field.png',k,x,y,273,273,l+1,[0,0,320,320])
  }
 }
 txt(16,710,'上方标注方位角与仰角。两行分别由一组三维高斯渲染，相机通过各自的预测位姿配准。',20,grey)
 finish('recon-'+id)
}
