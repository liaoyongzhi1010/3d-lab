const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'raw';const out=process.argv[3]||'figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=155, W=left+N*cols.length+18,H=126+N*rows.length+17;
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





const review=JSON.parse(fs.readFileSync('review.json'))
const hand={1:[170,43,98,146],2:[146,40,114,177],4:[60,40,85,168],5:[60,40,88,168]}
const reach={1:[177,75,94,96],2:[175,78,109,90],4:[31,79,114,88],5:[45,74,105,95]}
const box={H05:hand,H13:hand,H14:reach,H15:hand,
H01:{1:[158,19,114,155],2:[65,13,115,175]},
H19:{2:[100,73,132,94],3:[96,57,133,109],5:[94,68,132,108]},
X214:{1:[100,104,97,153],2:[67,104,91,162],5:[163,99,100,155]},
X082:{2:[54,76,216,100],5:[39,52,234,148]},
X080:{1:[45,42,173,140],5:[42,59,213,146]},
X106:{1:[49,45,225,107],5:[53,45,225,115]},
N18:{1:[39,42,203,134],5:[37,38,214,154]},
N24:{1:[78,39,159,140],2:[79,54,167,134],4:[80,44,164,142],5:[75,49,174,132]}}
const modes=[['raw','原始深度'],['opt','校正深度'],['A','无引导'],['B','固定深度'],['N','自适应'],['C','自适应＋交换'],['GT','真值']]
const vs=[1,2,3,4,5,6],cols=['输入原图',...vs.map(v=>'V'+v)]
for(const [id,[name,kind,obs,res,focus]] of Object.entries(review)){
 const seed=JSON.parse(fs.readFileSync(path.join(root,id,'source.json'))).seed
 const board=modes.map(([m,l])=>[l,m+'   /   '+seed,[[id+'/input',-1],...vs.map(i=>[id+'/'+m,i-1,m==='opt'||m==='raw'?null:box[id]?.[i]])]])
 draw(id,id+'    /    '+name+'     ·     '+kind,obs+'  '+res,cols,board,197)
}
for(const id of ['H05','H14']){
 const a=[['A','无引导'],['B','固定深度'],['C','自适应＋交换'],['GT','真值']]
 const rows=a.map(([m,t])=>[t,id+'  ·  '+m, [1,2,4,5].map(i=>[id+'/'+m,i-1,box[id][i],[28,17,265]])])
 draw(id==='H05'?'wave':'reach',id==='H05'?'举手玩偶    /    同一只手，举着还是垂着？':'伸手玩偶    /    手掌还在，手臂却断了',review[id][2]+'  '+review[id][3],['V1','V2','V4','V5'],rows,248)
 const ss=[42,123,2026].map(s=>[id,'种子  '+s,['A','B','C'].flatMap(m=>[2,5].map(i=>[(s===42?id:id+'s'+s)+'/'+m,i-1,box[id][i],[28,17,265]]))])
 draw(id+'-seeds',id+'    /    三次采样，输入和六张深度不变',id==='H05'?'检查举手的位置，同时注意种子 123 的手掌重复和后脑勺生出眼睛。':'手掌悬空只在种子 42 的无引导图中出现。种子 123 的完整方法在背面生成了眼睛。',['无引导 · V2','无引导 · V5','固定 · V2','固定 · V5','完整 · V2','完整 · V5'],ss,196)
}
const cs=[['H05',1,5],['X214',1,2],['H14',2,5]]
draw('compare','从手臂到马腿    /    看两个角度能否同时成立','红框标出相同位置。第一组看举手，第二组看尾根下方，第三组看手掌与肩膀的连接。完整方法包含自适应引导和高斯特征交换。',
['输入原图','无引导 ①','无引导 ②','固定 ②','完整 ①','完整 ②','真值 ②'],cs.map(([id,a,b])=>[review[id][0],id+'   V'+a+' / V'+b,[[id+'/input',-1],...[['A',a],['A',b],['B',b],['C',a],['C',b],['GT',b]].map(([m,v])=>[id+'/'+m,v-1,box[id][v]])]]),182)
draw('prior','TGS    /    一份三维高斯，六个相机','每组依次为原始深度、校正深度、几何置信度及实际空间权重。亮色表示数值高，权重保留了轮廓附近与背景的约束。',cols,
['H05','X082'].flatMap(id=>[['raw','原始深度'],['opt','校正深度'],['opt-conf','置信度'],['opt-weight','空间权重']].map(([m,l])=>[l,id,[[id+'/input',-1],...vs.map(i=>[id+'/'+m,i-1])]])),164)

draw('recheck','H05    /    同一种子，重新预测三维高斯','两次采样均使用种子 42。更换三维预测后检查手与脸是否分离，重跑结果单列，不纳入主表。',cols,[['H05','A','首次 · 无引导'],['H05','C','首次 · 完整'],['../recheck/fresh','C','重跑 · 完整'],['H05','GT','真值']].map(([id,m,l])=>[l,'H05   /   42',[['H05/input',-1],...vs.map(v=>[id+'/'+m,v-1,hand[v]])]]),176)
