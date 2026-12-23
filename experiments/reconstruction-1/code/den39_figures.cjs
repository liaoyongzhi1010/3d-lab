const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'experiment-preview/den39/raw';const out=process.argv[3]||'experiments/reconstruction-1/results/den39/figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=149, W=left+N*cols.length+18,H=126+N*rows.length+17;
 let buf=[],ds=new Map()
 const rect=(x,y,w,h,b,stroke='none',s=0)=>buf.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+b+'" stroke="'+stroke+'" stroke-width="'+s+'"/>')
 const t=(x,y,msg,sz=19,bold=0,col='#18304b',anchor='start')=>buf.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+sz+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+msg+'</text>')
 const pic=(file,x,y,v=-1,box,crop,points)=>{
 if(v===-2){
 const data=fs.readFileSync(path.join(root,file+'.jpg')).toString('base64')
 rect(x,y,N-4,N-4,'#eef2f5')
 buf.push('<image x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" preserveAspectRatio="xMidYMid meet" xlink:href="data:image/jpeg;base64,'+data+'"/>')
 return
 }
 const key=path.join(root,file+'.png')
 if(!ds.has(key))ds.set(key,{id:'im'+ds.size,raw:fs.readFileSync(key).toString('base64'),w:v>=20?1920:v>=10?960:640,h:v<0?640:v>=10?320:960})
 const id=ds.get(key).id
 let dim=v<0?640:320,ox=v<0?0:(v%2)*320,oy=v<0?0:Math.floor(v/2)*320
 if(v>=10){ox=(v-10)*320;oy=0}
 if(v>=20){ox=(v-20)*320;oy=0}
 if(crop){ox+=crop[0];oy+=crop[1];dim=crop[2]}
 rect(x,y,N-4,N-4,v<0?'#808080':'#192d40')
 buf.push('<svg x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" viewBox="'+[ox,oy,dim,dim].join(' ')+'"><use xlink:href="#'+id+'"/></svg>')
 if(points) for (const [px,py,label] of points){
 const xx=x+(px-ox%320)*(N-4)/dim,yy=y+(py-oy%320)*(N-4)/dim
 buf.push('<circle cx="'+xx+'" cy="'+yy+'" r="8.3" fill="#15324e" stroke="white" stroke-width="1.15"/>')
 t(xx,yy+4.3,label,12.5,1,'white','middle')
 }
 if(box){const [a,b,c,d]=box.map((value,index)=>(value-(index===0?ox%320:index===1?oy%320:0))*(N-4)/dim);rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,'#f6f8fb');t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')
 cols.forEach((c,j)=>t(left+N*(j+.5),105,c,18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=122+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2],v[3],v[4]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'})
}



const names={W116:'四柱靠背',W118:'六柱靠背',g01:'保健品盒',g03:'粉笔盒',g05:'卧室套件',g10:'主板包装',rotor:'三叶桨',spatula:'锅铲',plane:'飞机部件',clamp:'弹簧夹',wing:'机翼部件',shears:'剪刀',arch:'拱形积木',chain:'链条',drill:'电钻',mug:'杯子',g00:'马克杯',g02:'恐龙',g04:'螺旋桨飞机',g06:'烘焙器具',g07:'餐桌椅套件',g08:'积木车',g09:'船鞋',g12:'工具腰带',T10:'三脚凳',W101:'七柱椅背'}
const cols=['单张输入','V1 30°','V2 90°','V3 150°','V4 210°','V5 270°','V6 330°']
const exists=(c,f)=>fs.existsSync(path.join(root,c,f+'.png'))
const scans='g00 g02 g04 g06 g07 g08 g09 g12 g01 g03 g05 g10 T10 W101'.split(' ')
const boxes={g08:{1:[90,95,150,149],3:[78,113,147,110],4:[78,94,150,135]},T10:{1:[75,120,166,143],3:[75,120,166,143],5:[75,120,166,143]},W101:{0:[67,54,188,113],3:[70,49,196,114],4:[61,53,171,125]},g04:{0:[83,176,160,100],1:[125,157,121,96],2:[186,173,90,95],3:[96,144,136,97],5:[47,158,116,100]},g09:{1:[109,147,112,103],3:[98,111,156,100],5:[68,111,150,111]},rotor:{0:[135,47,92,121],2:[179,104,85,104],3:[81,28,98,132],5:[101,111,65,63]},spatula:{1:[123,143,154,69],2:[89,106,196,111],4:[96,121,145,105],5:[42,113,160,101]}}
const row=(c,k,a,b,mark=false)=>[a,b,[[c+'/input',-1],...Array.from({length:6},(_,i)=>[c+'/'+k,i,mark&&boxes[c]?.[i]])]]


function failures(){
 const main=root
 root=path.join(path.dirname(root),'cases')
 for(const [c,j,t1,t2,statement] of [
  ['W116',0,'4 组 / 3 组','3 组 / 3 组','两张生成图的计数趋同，高斯重建的中间仍只有一组可辨立柱。'],
  ['W118',1,'5 组 / 4 组','6 组 / 6 组','立柱数看起来恢复了。右侧白色表示不透明，黑色才是能透过去的空隙。']]){
  if(!exists(c,'G42'))continue
  const n=c==='W116'?4:6
  const arms=[['A42','A 无引导',t1],['B42','B 固定深度',t2],['G42','G 高斯约束',t2],['GT','GT 六图对照',n+' 组 / '+n+' 组']]
  const roi1=j===0?[41,42,170,143]:[78,77,171,76],roi2=[37,62,234,144]
  const all=[['raw','TGS 深度','单图预测'],...arms].map(([k,a,b])=>[a,b,[[c+'/input',-1],...Array.from({length:6},(_,i)=>[c+'/'+k,i,i===j?roi1:i===4?roi2:null])]])
  draw(c+'-six',c+'    /    '+names[c]+'    ·    原图、深度与完整六视图','种子 42，36 步。红框沿用原先筛查出的两个冲突视角，行名下方数字只统计这两个框里的可辨柱组。',cols,all,185)
  if(!exists(c,'G42-field'))continue
  const rows=arms.map(([k,a,b])=>[a,b,[[c+'/input',-1],[c+'/'+k,j,roi1],[c+'/'+k,4,roi2],[c+'/'+k+'-field',10,[57,55,213,120]],[c+'/'+k+'-alpha',10,[57,55,213,120]]]])
  draw(c+'-chain',c+'    /    '+names[c]+'    ·    从同一组六张图到高斯重建',statement+'   每行用全部六图重建，GT 行仅供诊断。',['输入原图','V'+(j+1)+' · 生成视角','V5 · 生成视角','新机位 · 90° / 0°','同机位 · 不透明度'],rows,231)
  const novel=arms.map(([k,a,b])=>[a,'六视图重建',['field','alpha'].flatMap(tag=>[10,11,12].map(v=>[c+'/'+k+'-'+tag,v]))])
  draw(c+'-novel',c+'    /    FreeSplatter-O-2DGS 重建的三个新机位','左侧是高斯渲染，右侧是同一组高斯的累积不透明度。白色表示有遮挡，黑色表示可透过。最下一行使用真值六图重建。',['90° / 0°','270° / 0°','105° / 12°','90° / 0°','270° / 0°','105° / 12°'],novel,188)
  if(exists(c,'G42-border-field')){
   const repaired=arms.map(([k,a,b])=>[a,b,[[c+'/input',-1],[c+'/'+k,j,roi1],[c+'/'+k,4,roi2],[c+'/'+k+'-border-field',10,[57,55,213,120]],[c+'/'+k+'-border-alpha',10,[57,55,213,120]]]])
   draw(c+'-border',c+'    /    '+names[c]+'    ·    保留前景空隙后的重建诊断','固定全部六张彩色图，统一使用边界估计的前景掩码。重建来自六图，不使用 TGS 深度或 GT 掩码。末行为 GT 六图对照。',['输入原图','V'+(j+1)+' · 生成视角','V5 · 生成视角','新机位 · 90° / 0°','同机位 · 不透明度'],repaired,226)
   const pair=arms.map(([k,a])=>[a,'锁定六张 RGB',[[c+'/'+k,j],[c+'/'+k+'-masks',20+j],[c+'/'+k+'-border-masks',20+j],[c+'/'+k+'-alpha',11],[c+'/'+k+'-border-alpha',11]]])
   draw(c+'-mask',c+'    /    固定六张彩色图，只改变重建前的分割','左侧核对同一张图的两种前景掩码，右侧比较两次高斯重建在 270° / 0° 的不透明度。黑色代表开口或背景，白色代表遮挡。',['输入重建的 V'+(j+1),'默认分割','边界背景估计','重建 · 默认','重建 · 替换后'],pair,216)
  }
 }

 if(exists('W118','G42-border-field')){
 const rows=[['A42','A 无引导','原版六视图'],['B42','B 固定深度','TGS 深度'],['G42','G 高斯约束','深度 + 去噪'],['GT','GT 六图对照','仅作诊断']].map(([k,a,b])=>[a,b,[
 ['W116/'+k,0,[42,43,167,145],[24,16,236]],['W116/'+k,4,[38,55,229,144],[20,21,260]],['W116/'+k+'-border-alpha',10,null,[37,33,242]],
 ['W118/'+k,1,[74,78,180,79],[54,23,231]],['W118/'+k,4,[38,55,229,144],[20,21,260]],['W118/'+k+'-border-alpha',10,null,[37,33,242]]]])
 draw('failures','从视角冲突到重建开口   /   两个已知失败案例，同一种子','各取两个冲突视角，重建使用全部六图和统一的边界背景分割。白色表示遮挡，数靠背内部黑色开口。四柱应有 3 个，六柱应有 5 个。',['四柱 · V1','四柱 · V5','重建 · 90°','六柱 · V2','六柱 · V5','重建 · 90°'],rows,202)
 }
 root=main
}
failures()


const cases='g09 g04 T10 W101 rotor spatula g08 g10 wing clamp g02 g07 g00 g06 g12 g01 g03 g05'.split(' ')
for(const c of cases) for(const s of [42,123]){
 if(process.argv[4]&&process.argv[4]!==c)continue
 const id=c+'-'+s
 const arms=[['A42','A 无引导','原版生成'],['B'+s,'B 固定深度','强度 0.5'],['G'+s,'G 高斯约束','特征交换'],['K'+s,'K 强度交换','独立消融']].filter(([k])=>exists(c,k)&&(s===42||k[0]!=='A'))
 if(!arms.length)continue
 const gt=exists(c,'GT')
 const data=[['raw','TGS 深度','同一高斯场'],...arms,...(gt?[['GT','GT 渲染','仅供评测']]:[])].map(([k,a,b])=>row(c,k,a,b,true))
 draw(id,names[c]+'   /   先横向核对同一部件，再纵向比较方法   ·   种子 '+s,'相机顺序相同。红框只标观察区域。视角改变可能自然遮挡部件，不能只凭某一视角少了一个部件判定结构冲突。',cols,data,166)
 const rays=arms.filter(([k])=>exists(c,k+'-rays')).map(([k,a])=>row(c,k+'-rays',a,'五视角检验'))
 if(rays.length)draw(id+'-rays',names[c]+'   /   六图间的轮廓支持检查   ·   种子 '+s,'红色前景在当前射线上找不到同时落入其余五幅轮廓的位置，允许 1 像素偏差。青色表示找到。完全独立于 GT 和预测深度。',cols,rays,146)
 if(gt)draw(id+'-map',names[c]+'   /   真值共见点诊断   ·   种子 '+s,'红色为至少 34% 的对应点前景判断冲突，橙色为至少一半共同漏掉且未标红，青色为其余有对应的点。',cols,
 [row(c,'GT','GT 渲染','仅供评测'),...arms.filter(([k])=>k[0]!=='A').map(([k,a])=>row(c,k+'-truthmap',a,'共见点诊断'))],145)
}


// These manually identified sites are for the visual audit only. No effect on inference.
function structure(seed) {
 const positions={
  gt:[[82,106,131,154,177,201,223],[86,113,139,165,190,215,239],[88,101,115,131,149,168,190]],
  rgb:[[77,104,128,151,174,197,219],[89,116,142,167,191,214,240],[99,119,136,155,176,202]]}
 const col=['输入原图','V1 · 30°','V4 · 210°','V5 · 270°']
 const crops=[[54,50,192],[66,48,192],[55,48,192]]
 let items=[['B'+seed,'B 固定深度','7 / 7 / 6 组'],['G'+seed,'G 高斯约束','7 / 7 / 6 组'],['GT','GT 同机位','7 / 7 / 7 组']]
 const rows=items.map(([k,a,b])=>[a,b,[['W101/input',-1],...[0,3,4].map((v,i)=>{
 const xs=(k==='GT'?positions.gt:positions.rgb)[i]
 return ['W101/'+k,v,i===2?[69,62,167,160]:null,crops[i],xs.map((x,j)=>[x,[122,117,143][i]+(x-160)*[-.06,.11,.48][i],j+1])]
 })]])
 draw('structure-W101-'+seed,'椅背   /   同一排立柱，在不同视角能分辨出几组？    ·    种子 '+seed,'圆点为人工标出的可辨柱组，按画面从左到右编号。V5 远端可能合并，不能由此断言三维物体少了一根柱。',col,rows,269)
}
for (let s of [42,123]) if(exists('W101','G'+s)) structure(s)
function spatula(){
 const angles=[0,2,5],rect=[[101,87,115,111],[108,101,155,104],[68,106,166,105]]
 const data=[['A42','A 无引导','出现分叉和孔洞'],['B42','B 固定深度','分叉已消失'],['G42','G 高斯约束','未见额外修复']]
 draw('structure-spatula','实拍锅铲   /   铲头和手柄之间有几条连接？    ·    种子 42','从左到右看同一组生成结果。V3、V6 出现环状分叉，固定引导后已消失。实拍样本没有同机位真值。',['输入原图','V1 · 连接处','V3 · 连接处','V6 · 连接处'],
 data.map(([k,a,b])=>[a,b,[['spatula/input',-1],...angles.map((v,i)=>['spatula/'+k,v,rect[i]])]]),273)
}
spatula()


function inset(c,s,a){
 const src=c+'/diff'+a+s
 const boxfile=path.join(root,src+'.json')
 if(!exists(c,'B'+s)||!exists(c,a+s)||!fs.existsSync(boxfile))return
 const q=JSON.parse(fs.readFileSync(boxfile)).sort((l,r)=>r.window_mae-l.window_mae)[0]
 const v=q.view,rect=[q.x,q.y,96,96],z=[q.x,q.y,96]
 return [names[c],'V'+(v+1)+' · 种子 '+s,[[c+'/input',-1],[c+'/B'+s,v,rect],[c+'/'+a+s,v,rect],[c+'/B'+s,v,null,z],[c+'/'+a+s,v,null,z],[src,v,null,z],...(exists(c,'GT')?[[c+'/GT',v,null,z]]:[])]]
}
function closeup(k,ids,s=42,a='G'){
 const rows=ids.map(c=>inset(c,s,a)).filter(Boolean)
 if(!rows.length)return
 const cols=['输入','B 固定深度',a+' '+(a==='G'?'高斯约束':'强度交换'),'B 局部',a+' 局部','差值 ×8']
 if(rows.some(r=>r[2].length===7))cols.push('GT 局部')
 draw(k, '去噪过程的改变   /   '+(a==='G'?'共享高斯上的特征交换':'共享高斯上的前景强度交换'),'每件取六视图中变化最大的 96 × 96 区域。白色表示平均绝对像素差较大，不代表改善。其余各列来自未经修饰的输出。',cols,rows,179)
}
closeup('first-detail',['g09','g04','T10','W101'])
closeup('photo-detail',['rotor','spatula','wing','clamp'])
closeup('scan-detail',['g08','g02','g07','g10'])
closeup('contrast-detail',['g09','g04','T10','W101'],42,'K')
closeup('repeat-detail',['g09','g04','T10','W101'],123)
