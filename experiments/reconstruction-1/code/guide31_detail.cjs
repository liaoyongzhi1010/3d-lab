// Fixed crops of measured views and renders. Frame colors and labels are outside the data.
const fs=require('fs'),cp=require('child_process'),path=require('path')
const [dir,out]=process.argv.slice(2),ink='#19344d',red='#d12441',teal='#006d60',muted='#526b80'
for(const full of [false,true]){
 const cases=full?['W116','W118']:['W116','W118','W117']
 let defs='',body='',y=114,W=1800
 function label(x,y,t,size=21,color=ink,w=550,center=false){
  body+='<text x="'+x+'" y="'+y+'" fill="'+color+'" font-family="PingFang SC,Hiragino Sans GB,Arial,sans-serif" font-size="'+size+'" font-weight="'+w+'" text-anchor="'+(center?'middle':'start')+'">'+t+'</text>'
 }
 function rect(x,y,w,h,c,s='none',b=0){body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+s+'" stroke-width="'+b+'"/>'}
 label(23,46,full?'相同物体，三个种子   /   生成视角与最终网格':'椅背立柱与间隙   /   放大对比',33)
 label(1190,43,'Zero123++ v1.1   ·   '+(full?'42 / 123 / 2026':'种子 42')+'   ·   FreeSplatter-O-2DGS',21,muted,450,false)
 const headers=['无引导','无引导 V5','校正引导','校正引导 V5','无引导网格','只加掩码','只校正引导','引导＋掩码','GT 网格']
 const col=i=>112+i*186
 headers.forEach((h,i)=>label(col(i)+88,92,h,21,i==1||i==4?red:i==3||i==7?teal:ink,650,true))
 for(let c of cases)for(let seed of (full?[42,123,2026]:[42])){
  let p=path.join(dir,c),read=n=>JSON.parse(fs.readFileSync(path.join(p,n+'.json'))),base=read('baseline')
  let suf=seed===42?'':String(seed),a='A'+suf,b='fit'+suf,v=c=='W118'?2:1
  label(12,y+52,c,26); label(12,y+85,'s '+seed,20,muted,400)
  let names=[[a,v],[a,5],[b,v],[b,5],['A'+seed],['Amask'+suf],[b],['fitmask'+suf],['truth']]
  for(let [i,[name,view]] of names.entries()){
   let x=col(i),id=c+name+(view?'':'-mesh'),str=view?name:name+'-mesh'
   let [w,h]=view?[640,960]:[3200,400],box=view?[320*((view-1)%2)+38,320*Math.floor((view-1)/2)+27,244,183]:[2824,8,352,264]
   if(!defs.includes('id="'+id+'"'))defs+='<image id="'+id+'" width="'+w+'" height="'+h+'" xlink:href="data:image/png;base64,'+fs.readFileSync(path.join(p,str+'.png')).toString('base64')+'"/>'
   body+='<svg x="'+x+'" y="'+y+'" width="176" height="132" viewBox="'+box.join(' ')+'" overflow="hidden"><use xlink:href="#'+id+'"/></svg>'
   let color=i==1||i==4?red:i==3||i==7?teal:ink
   if(color!==ink)rect(x-1,y-1,178,134,'none',color,3)
   let score=view?null:base[name]||read(name+'-score')
   let sub=view?'V'+view:score.apertures+' 道'+(score.fscore?'  /  '+score.fscore.toFixed(3):'   GT')
   label(x+88,y+162,sub,19,color,550,true)
  }
  y+=191
 }
 label(19,y+14,'红框标出无引导 V5 和对应网格，绿框标出校正后的 V5 和加掩码的网格。网格下方为投影中封闭间隙数与 F-score@0.02。',21,muted,400)
 label(19,y+48,'校正使用原图颜色、规则结构和已知相机。掩码只在重建前限制前景。完整六视图、原始 3DGS 深度及 GT 见各物体对照图。',20,muted,400)
 const H=y+74
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,full?'repeats.png':'focus.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><rect width="100%" height="100%" fill="white"/><defs>'+defs+'</defs>'+body+'</svg>',maxBuffer:1e7})
}
