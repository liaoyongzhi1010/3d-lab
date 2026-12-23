// Display raw experiment tiles and normalized mesh renderings without changing their contents.
const fs=require('fs'),cp=require('child_process'),path=require('path')
const [root,out,...cases]=process.argv.slice(2)
for(let c of cases){
 const dir=path.join(root,c),file=n=>path.join(dir,n),has=n=>fs.existsSync(file(n)),read=n=>JSON.parse(fs.readFileSync(file(n+'.json')))
 const base=read('baseline'),values=read('depth_scores'),k=c=='G17'?5:7
 const rows=[['SI','预测深度',null,'轮廓 IoU  '+values.SI.mean.toFixed(3)],['A','无引导','A42',base.A42],['B','预测深度引导','B',read('B-score')]]
 if(has('fit-score.json'))rows.push(['adjusted','校正深度',null,'轮廓 IoU  '+values.fit.mean.toFixed(3)],['fit','校正深度引导','fit',read('fit-score')])
 if(has('fitmask-score.json'))rows.push(['fit','引导＋掩码','fitmask',read('fitmask-score')])
 if(has('nosimask-score.json'))rows.push(['nosimask','去掉 SI 初值','nosimask',read('nosimask-score')])
 if(has('GTdepth-score.json'))rows.push(['GTdepth','GT 深度引导','GTdepth',read('GTdepth-score')])
 rows.push(['GT','真实值 GT','truth','原始网格'])
 let body='',defs='',ink='#19344d',muted='#4c6375',green='#006e60',red='#cd283f',W=1870,H=rows.length*201+209
 function text(x,y,t,s=21,color=ink,b=600,center=false){body+='<text x="'+x+'" y="'+y+'" font-size="'+s+'" font-weight="'+b+'" font-family="PingFang SC,Hiragino Sans GB,Arial,sans-serif" fill="'+color+'" text-anchor="'+(center?'middle':'start')+'">'+t+'</text>'}
 function rect(x,y,w,h,color){body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+color+'"/>'}
 function tile(n,i,x,y,w){
  let s=n.endsWith('-mesh')?400:n=='input'?640:320,cols=s==400?8:s==640?1:2
  if(!defs.includes('id="'+n+'"'))defs+='<image id="'+n+'" width="'+(cols*s)+'" height="'+(cols===2?960:s)+'" xlink:href="data:image/png;base64,'+fs.readFileSync(file(n+'.png')).toString('base64')+'"/>'
  body+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" viewBox="'+[i%cols*s,Math.floor(i/cols)*s,s,s].join(' ')+'" overflow="hidden"><use xlink:href="#'+n+'"/></svg>'
 }
 rect(0,0,W,H,'white')
 text(24,46,c+'    /    从单图预测深度到六视图与最终网格',34)

 text(1228,44,'Zero123++ v1.1    ·    Seed 42    ·    36 步    ·    ControlNet 0.5',21,muted,400)
 text(118,105,'原始输入',22,ink,650,true)
 for(let j=0;j<6;j++)text(539+204*j,105,'V'+(j+1),22,ink,700,true)
 text(1760,105,'网格 / 对照',22,ink,700,true)
 tile('input',0,8,128,218)
 text(24,391,'读图说明',22)
 ;['同一张输入图','同一组采样参数','深度图黑底显示','右列统一视角','F 为 F-score@0.02',...(base.truth.apertures!=null?['孔数为投影中','可辨的封闭间隙']:[])].forEach((t,j)=>text(24,430+j*33,t,18,muted,400))
 rows.forEach(([n,note,m,stat],r)=>{
  const y=121+201*r,clr=n=='B'?red:n=='fit'||n=='GT'?green:ink
  rect(236,y,196,197,'#f2f6fa')
  text(334,y+77,note,23,clr,680,true)
  if(typeof stat=='string')text(334,y+118,stat,18,muted,450,true)
  else {text(334,y+117,'F   '+stat.fscore.toFixed(4),21,clr,550,true)
   if(stat.apertures!=null)text(334,y+150,'可辨孔数   '+stat.apertures,18,muted,450,true)}
  for(let j=0;j<6;j++){let x=440+204*j;if(!m)rect(x,y,197,197,'#101620');tile(n,j,x,y,197)}
  if(m)tile(m+'-mesh',k,1661,y,197)
  else {rect(1661,y,197,197,'#101620');tile('refdepth',4,1661,y,197);rect(1661,y,197,27,'#334454');text(1760,y+20,'GT 深度 V5',16,'#ffffff',550,true)}
 })
 text(22,H-31,'右列为同一 FreeSplatter-O-2DGS 流程提取的网格，末行为真值。'+(has('fit-score.json')?'校正依赖类别结构和颜色分区。掩码仅影响重建。去掉 SI 时用固定初值拟合并加掩码。':'本图仅作无引导与原始预测深度引导对比。'),19,muted,400)
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,c+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+defs+'</defs>'+body+'</svg>'})
}
